#!/usr/bin/env python3
"""
N1: the full GPT-2 pipeline on Pythia-410M (GPT-NeoX) and SmolLM2-360M
(Llama, grouped-query). Pre-specified in revision/prespec/N1_new_architectures.md
(frozen 2026-12-18, before any run) and reported regardless of outcome.

One stage per step of the pre-spec:
  A  main pipeline, zero and mean (RQ0, RQ1, RQ2, zero vs mean)
  B  robustness: C1 (20 random partitions) and C2 (sequence control)
  C  resample ablation on copying (R1-R4)
  D  arithmetic answer format (diagnostic for both models; for SmolLM2 also
     the full no-space rescoring)
Every statistic, seed and control procedure is the existing scripts'. Their
functions are imported where they can be called as they are; the loops
that live inside their run() functions are transcribed here, because those
functions write with mode "w", read reference numbers from
neurips/experiment_results/ or accept only GPT-2 and DistilGPT2.

Sanity checks (each stops the run if it fails):
  * every session, before the new model is loaded: GPT-2 zero ablation on
    the copying held-out split reproduces every saved per-head held-out
    Delta in neurips/experiment_results/gpt2_results.json within 1e-4;
  * torch and transformers are the pinned versions;
  * A: the unablated copying log-probabilities are computed twice and are
    identical, and the baseline is the same under every method;
  * B, C, D first reproduce numbers from the model's step-A file;
  * on resume, every partly done sweep recomputes its unablated baseline
    and must match the checkpointed one, on the same data.

Save and resume: each sweep (one ablation method on one example set, all
heads) is checkpointed after every layer under --work-dir. A finished
stage is written to revision/experiment_results/ with mode "x" and is
never overwritten; on a rerun, finished stages are loaded and skipped.
To resume after a stop, run the same command again.

Usage:
  python -u scripts/run_new_architectures.py --model pythia-410m
  python scripts/run_new_architectures.py --model pythia-410m --status
  python scripts/run_new_architectures.py --summarize   # both models done
"""

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_camera_ready_robustness import (  # noqa: E402
    N_PARTITIONS,
    PARTITION_SEED_BASE,
    contrast_vs_random,
)
from scripts.run_neurips_experiments import (  # noqa: E402
    ARITHMETIC_SEED,
    CONTROL_SAMPLING_SEED,
    INDUCTION_SEED,
    N_BOOTSTRAP,
    N_CONTROL_DRAWS,
    TOP_K,
    jsonable_head_dict,
    per_head_delta_arrays,
    per_head_delta_means,
    rq2_statistics,
)
from scripts.run_qwen_arith_corrected_format import contrast as arith_contrast  # noqa: E402
from scripts.run_qwen_arith_corrected_format import single_head_delta  # noqa: E402
from scripts.run_resample_copying import (  # noqa: E402
    PRIMARY_SOURCE_SEED,
    SENSITIVITY_SOURCE_SEEDS,
    pearson,
    reading,
    self_source_check,
    set_vs_controls,
    top_k,
)
from scripts.run_variable_length_copying import holm  # noqa: E402
from src.ablation import (  # noqa: E402
    ValidatedHeadAblator,
    capture_out_proj_inputs,
    copying_token_signature,
    match_resample_sources,
    register_head_intervention,
)
from src.controls import (  # noqa: E402
    bootstrap_mean_ci,
    empirical_percentile,
    mean_effect_for_head_set,
    sample_layer_matched_head_sets,
    sample_random_head_sets,
    spearman_rank_correlation,
    specificity_statistic,
)
from src.dataset import (  # noqa: E402
    get_arithmetic_control_tasks,
    get_induction_tasks,
    get_sequence_continuation_tasks,
)
from src.metrics import (  # noqa: E402
    _build_batch,
    is_valid_qa,
    logprob_of_continuation_batch,
    teacher_forced_exact_match_batch,
    tokenize_qa,
)
from src.model_loader import ModelLoader  # noqa: E402

PRESPEC = "revision/prespec/N1_new_architectures.md"
OUT_DIR = ROOT / "revision" / "experiment_results"
WORK_ROOT = ROOT / "revision" / "n1_checkpoints"
SAVED = ROOT / "neurips" / "experiment_results"

MODELS = {
    "pythia-410m": {
        "hf_id": "EleutherAI/pythia-410m",
        "revision": "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
        "num_layers": 24, "num_heads": 16,
        "n_sequence": 129,
        "arith_rescoring": False,
    },
    "smollm2-360m": {
        "hf_id": "HuggingFaceTB/SmolLM2-360M",
        "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        "num_layers": 32, "num_heads": 15,
        "n_sequence": 37,
        "arith_rescoring": True,
    },
}
PINNED_VERSIONS = {"torch": "2.8.0", "transformers": "4.57.3"}
STAGES = ("A", "B", "C", "D")
OUTPUT_SUFFIX = {"A": "n1_pipeline", "B": "n1_robustness", "C": "n1_resample_copying", "D": "n1_arith_format"}

N_COPY = 200
N_ARITH = 200
ARITH_MAX_OPERAND = 20
GPT2_SANITY_TOL = 1e-4      # pre-spec: per-head held-out Delta vs gpt2_results.json
B_SANITY_TOL = 1e-4         # pre-spec: original partition vs the step-A file
C_BASELINE_TOL = 1e-4       # as run_resample_copying.py
C_SELF_SOURCE_TOL = 1e-5    # as run_resample_copying.py
D_SANITY_TOL = 1e-3         # pre-spec: as the Qwen2.5 rescoring
RESUME_BASELINE_TOL = 1e-6  # a resumed sweep's baseline vs its checkpoint
MEANS_TOL = 1e-6            # recomputed reference means vs their checkpoint

# Files whose contents decide the numbers; a checkpoint is only resumed by
# the same code.
CODE_FILES = (
    "scripts/run_new_architectures.py",
    "scripts/run_neurips_experiments.py",
    "scripts/run_camera_ready_robustness.py",
    "scripts/run_resample_copying.py",
    "scripts/run_qwen_arith_corrected_format.py",
    "scripts/run_variable_length_copying.py",
    "src/ablation.py",
    "src/controls.py",
    "src/dataset.py",
    "src/metrics.py",
    "src/model_loader.py",
)


class SanityError(SystemExit):
    """A pre-specified sanity check failed: the run stops."""

    def __init__(self, msg):
        super().__init__(f"SANITY CHECK FAILED: {msg}")


class CheckpointMismatch(SystemExit):
    """A checkpoint does not belong to this run: the run stops."""

    def __init__(self, msg):
        super().__init__(f"CHECKPOINT MISMATCH: {msg}")


# ---------------------------------------------------------------------------
# small helpers

def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def head_key(h):
    return f"{h[0]}_{h[1]}"


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def data_sha256(*lists):
    return sha256_text(json.dumps([list(x) for x in lists]))


def code_sha256(root=ROOT, files=CODE_FILES):
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        h.update((root / f).read_bytes())
    return h.hexdigest()


def git_info():
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    dirty = run("status", "--porcelain", "--untracked-files=no", "--", *CODE_FILES)
    return {"git_commit": run("rev-parse", "HEAD"), "git_branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "code_files_modified_since_commit": dirty.splitlines() if dirty else []}


def base_version(v):
    return v.split("+")[0]


def check_versions(torch_version=None, transformers_version=None):
    found = {"torch": base_version(torch_version or torch.__version__),
             "transformers": base_version(transformers_version or transformers.__version__)}
    if found != PINNED_VERSIONS:
        raise SanityError(f"versions {found} != pinned {PINNED_VERSIONS}")
    return found


def atomic_write_bytes(path, data):
    """Checkpoint write: a crash leaves either no file or a complete one."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=2).encode())


def write_result(path, obj):
    """Result write: serialise first, then open with mode "x", so a result
    file is never overwritten and a serialisation error creates no file."""
    text = json.dumps(obj, indent=2)
    with open(path, "x") as f:
        f.write(text)


def output_path(out_dir, model_key, stage):
    return Path(out_dir) / f"{model_key}_{OUTPUT_SUFFIX[stage]}.json"


def setup_tokenizer(tok):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


# ---------------------------------------------------------------------------
# work directory: manifest, sweep plan, checkpointed sweeps

def fingerprint(model_key):
    spec = MODELS[model_key]
    return {"model_key": model_key, "hf_id": spec["hf_id"], "revision": spec["revision"],
            "torch": base_version(torch.__version__), "transformers": base_version(transformers.__version__),
            "code_sha256": code_sha256()}


def open_work_dir(work_dir, fp):
    """Create the work directory, or check that an existing one was made by
    the same model, revision, library versions and code. Logs the session."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ignore = work_dir.parent / ".gitignore"
    if work_dir.parent == WORK_ROOT and not ignore.exists():
        ignore.write_text("*\n")
    manifest = work_dir / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        diff = {k: (saved.get(k), v) for k, v in fp.items() if saved.get(k) != v}
        if diff:
            raise CheckpointMismatch(
                f"{work_dir} was made by a different setup {diff}. Its partial sweeps cannot be resumed by "
                f"this code; pass a new --work-dir (finished stage files in the output directory are kept "
                f"and reused).")
    else:
        atomic_write_json(manifest, {**fp, "created_utc": datetime.now(timezone.utc).isoformat()})
    with open(work_dir / "sessions.log", "a") as f:
        f.write(json.dumps({"start_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                            **git_info()}) + "\n")
    return work_dir


def sweep_plan(model_key):
    """(stage, sweep name) for every per-head sweep, in run order."""
    plan = [("A", n) for n in ("A_zero_discovery", "A_naive_discovery", "A_zero_heldout", "A_zero_arith",
                               "A_mean_discovery", "A_mean_heldout", "A_mean_arith")]
    plan += [("B", n) for n in ("B_zero_copy_discovery", "B_zero_copy_heldout", "B_zero_arith",
                               "B_zero_sequence", "B_mean_sequence")]
    plan += [("C", f"C_resample_s{s}_{split}")
             for s in (PRIMARY_SOURCE_SEED,) + tuple(SENSITIVITY_SOURCE_SEEDS) for split in ("discovery", "heldout")]
    if MODELS[model_key]["arith_rescoring"]:
        plan += [("D", "D_zero_arith_nospace"), ("D", "D_mean_arith_nospace")]
    return plan


def progress(work_dir, model_key, out_dir=OUT_DIR):
    """Layer-sweeps done / total (a finished stage counts as fully done)."""
    n_layers = MODELS[model_key]["num_layers"]
    done = total = 0
    for stage, name in sweep_plan(model_key):
        total += n_layers
        if output_path(out_dir, model_key, stage).exists():
            done += n_layers
        else:
            d = Path(work_dir) / name
            done += len(list(d.glob("layer_*.npy"))) if d.exists() else 0
    return done, total


class Session:
    """Per-session timing for the progress line's rough ETA."""

    def __init__(self, work_dir, model_key, out_dir):
        self.work_dir, self.model_key, self.out_dir = work_dir, model_key, out_dir
        self.layer_seconds = []

    def report(self, label, layer, n_layers, seconds):
        self.layer_seconds.append(seconds)
        done, total = progress(self.work_dir, self.model_key, self.out_dir)
        eta_h = (total - done) * float(np.mean(self.layer_seconds)) / 3600
        log(f"{label}: layer {layer + 1}/{n_layers} in {seconds:.0f} s | overall {done}/{total} layer-sweeps "
            f"({100 * done / total:.1f}%) | rough ETA {eta_h:.1f} h")


def checkpointed_sweep(model, tokenizer, device, sweep_dir, questions, answers, register,
                       num_layers, num_heads, data_key=None, session=None, label=None):
    """Per-head ablated log-probabilities over every (layer, head), saved after
    each layer. Same numbers as ValidatedHeadAblator.compute_all_head_effects
    (one batched forward pass per head, the same hooks and metric).

    register(layer, head) installs one intervention and returns its handle.
    `data_key` identifies everything the sweep depends on besides the model
    (default: the questions and answers). Returns (baseline, effects) as
    compute_all_head_effects does."""
    sweep_dir = Path(sweep_dir)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    key = data_key or data_sha256(questions, answers)
    baseline = logprob_of_continuation_batch(model, tokenizer, questions, answers, device)
    meta_path = sweep_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["data_sha256"] != key:
            raise CheckpointMismatch(f"{sweep_dir}: checkpointed on different data")
        dev = float(np.max(np.abs(np.asarray(baseline) - np.asarray(meta["baseline"]))))
        if dev > RESUME_BASELINE_TOL:
            raise CheckpointMismatch(f"{sweep_dir}: baseline differs from checkpoint by {dev:.2e}")
    else:
        atomic_write_json(meta_path, {"data_sha256": key, "n_examples": len(questions),
                                      "num_layers": num_layers, "num_heads": num_heads, "baseline": baseline})
    effects = {}
    for layer in range(num_layers):
        path = sweep_dir / f"layer_{layer:02d}.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape != (num_heads, len(questions)):
                raise CheckpointMismatch(f"{path}: shape {arr.shape} != {(num_heads, len(questions))}")
        else:
            t0 = time.time()
            rows = []
            for head in range(num_heads):
                handle = register(layer, head)
                try:
                    rows.append(logprob_of_continuation_batch(model, tokenizer, questions, answers, device))
                finally:
                    handle.remove()
            arr = np.asarray(rows, dtype=np.float64)
            buf = _npy_bytes(arr)
            atomic_write_bytes(path, buf)
            if session is not None:
                session.report(label or sweep_dir.name, layer, num_layers, time.time() - t0)
        for head in range(num_heads):
            effects[(layer, head)] = arr[head].tolist()
    return baseline, effects


def _npy_bytes(arr):
    import io
    b = io.BytesIO()
    np.save(b, arr)
    return b.getvalue()


def stable_means(ablator, work_dir, name, questions, answers):
    """Reference means for mean ablation, checkpointed so every session of
    a sweep uses the same vectors; a recomputation must match them."""
    means = ablator.compute_head_means(questions, answers)
    path = Path(work_dir) / f"{name}.npz"
    if path.exists():
        saved = np.load(path)
        for layer, v in means.items():
            s = saved[str(layer)]
            dev = float(np.max(np.abs(s - v.numpy())))
            if dev > MEANS_TOL:
                raise CheckpointMismatch(f"{path}: layer {layer} means differ by {dev:.2e}")
        return {layer: torch.from_numpy(saved[str(layer)]) for layer in means}
    import io
    b = io.BytesIO()
    np.savez(b, **{str(layer): v.numpy() for layer, v in means.items()})
    atomic_write_bytes(path, b.getvalue())
    return means


# ---------------------------------------------------------------------------
# sanity check that runs before either new model is loaded

def compare_per_head(recomputed, saved, tol):
    """Largest |recomputed - saved| over heads, and the heads above tol."""
    devs = {k: abs(recomputed[k] - saved[k]) for k in saved}
    worst = max(devs.values())
    return worst, sorted(k for k, d in devs.items() if d > tol)


def gpt2_sanity():
    """Pre-spec: GPT-2 zero ablation on copying (seed 0, N = 200) must
    reproduce every saved per-head held-out Delta within 1e-4."""
    t0 = time.time()
    saved = json.loads((SAVED / "gpt2_results.json").read_text())["rq2_candidate_vs_controls"]["per_head_delta_heldout"]
    loader = ModelLoader("gpt2").load()
    model, tok, device = loader.get_model(), setup_tokenizer(loader.get_tokenizer()), loader.get_device()
    q, a = get_induction_tasks(tok, n=N_COPY, seed=INDUCTION_SEED)
    half = len(q) // 2
    ablator = ValidatedHeadAblator(model, tok, device)
    base, eff = ablator.compute_all_head_effects(q[half:], a[half:], "head_ablation")
    recomputed = jsonable_head_dict(per_head_delta_means(base, eff))
    worst, bad = compare_per_head(recomputed, saved, GPT2_SANITY_TOL)
    del ablator, model, loader, eff
    gc.collect()
    log(f"GPT-2 sanity: max |recomputed - saved| held-out Delta over {len(saved)} heads = {worst:.2e} "
        f"({time.time() - t0:.0f} s)")
    if bad:
        raise SanityError(f"GPT-2 held-out per-head Delta differs from gpt2_results.json by {worst:.2e} "
                          f"(> {GPT2_SANITY_TOL}) at {bad[:10]}")
    return {"max_abs_dev": worst, "n_heads": len(saved), "tolerance": GPT2_SANITY_TOL,
            "reference": "neurips/experiment_results/gpt2_results.json rq2_candidate_vs_controls.per_head_delta_heldout"}


# ---------------------------------------------------------------------------
# the run context: one model, its data and its work directory

class Ctx:
    def __init__(self, model_key, model, tok, device, work_dir, out_dir, session):
        self.key, self.spec = model_key, MODELS[model_key]
        self.model, self.tok, self.device = model, tok, device
        self.work, self.out, self.session = Path(work_dir), Path(out_dir), session
        self.num_layers = model.config.num_hidden_layers
        self.num_heads = model.config.num_attention_heads
        self.all_heads = [(l, h) for l in range(self.num_layers) for h in range(self.num_heads)]
        self.ablator = ValidatedHeadAblator(model, tok, device)
        self.copy_q, self.copy_a = get_induction_tasks(tok, n=N_COPY, seed=INDUCTION_SEED)
        self.arith_q, self.arith_a = get_arithmetic_control_tasks(
            tok, n=N_ARITH, seed=ARITHMETIC_SEED, max_operand=ARITH_MAX_OPERAND)
        self.half = len(self.copy_q) // 2
        self.disc = (self.copy_q[:self.half], self.copy_a[:self.half])
        self.held = (self.copy_q[self.half:], self.copy_a[self.half:])
        self.gpt2_sanity = None

    def sweep(self, name, qs, ans, method, means=None, source=None, data_key=None):
        if method == "resample":
            def register(l, h):
                return register_head_intervention(self.model, l, h, "resample", source=source)
        else:
            internal = {"zero": "head_ablation", "mean": "mean_ablation", "naive": "naive_post_projection"}[method]

            def register(l, h):
                return self.ablator._register(l, h, internal, means)
        log(f"{name}: {len(qs)} examples x {len(self.all_heads)} heads ({method})")
        return checkpointed_sweep(self.model, self.tok, self.device, self.work / name, qs, ans, register,
                                  self.num_layers, self.num_heads, data_key=data_key, session=self.session,
                                  label=name)

    def config(self, stage, t0, extra=None):
        return {
            "model_name": self.spec["hf_id"], "model_key": self.key, "revision": self.spec["revision"],
            "device": self.device, "dtype": "float32", "attn_implementation": self.model.config._attn_implementation,
            "num_layers": self.num_layers, "num_heads": self.num_heads,
            "num_key_value_heads": getattr(self.model.config, "num_key_value_heads", self.num_heads),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "torch_threads": torch.get_num_threads(),
            **git_info(), "code_sha256": code_sha256(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "design": f"{PRESPEC} (step {stage}), pre-specified",
            "seeds": {"induction": INDUCTION_SEED, "arithmetic": ARITHMETIC_SEED,
                      "control_sampling": CONTROL_SAMPLING_SEED},
            "top_k_candidates": TOP_K, "n_bootstrap": N_BOOTSTRAP, "n_control_draws": N_CONTROL_DRAWS,
            "work_dir": str(self.work.relative_to(ROOT)) if self.work.is_relative_to(ROOT) else str(self.work),
            "sessions": [json.loads(line) for line in (self.work / "sessions.log").read_text().splitlines()],
            "wall_clock_seconds_last_session": round(time.time() - t0, 2),
            **(extra or {}),
        }


# ---------------------------------------------------------------------------
# step A: main pipeline, zero and mean

def summarize_baseline(ctx, qs, ans):
    """As run_neurips_experiments.run(): exact match and log-probability
    with bootstrap CIs (seeds 1 and 2)."""
    acc = teacher_forced_exact_match_batch(ctx.model, ctx.tok, qs, ans, ctx.device)
    lp = logprob_of_continuation_batch(ctx.model, ctx.tok, qs, ans, ctx.device)
    acc_mean, acc_lo, acc_hi = bootstrap_mean_ci([float(x) for x in acc], N_BOOTSTRAP, seed=1)
    lp_mean, lp_lo, lp_hi = bootstrap_mean_ci(lp, N_BOOTSTRAP, seed=2)
    return {"n": len(qs), "accuracy_mean": acc_mean, "accuracy_ci95": [acc_lo, acc_hi],
            "logprob_mean": lp_mean, "logprob_ci95": [lp_lo, lp_hi], "logprob_per_example": lp}


def stage_a(ctx):
    t0 = time.time()
    disc_q, disc_a = ctx.disc
    held_q, held_a = ctx.held

    # RQ1, with the pre-spec's "computed twice and identical" check
    baselines = {"induction_full": summarize_baseline(ctx, ctx.copy_q, ctx.copy_a),
                 "arithmetic_control": summarize_baseline(ctx, ctx.arith_q, ctx.arith_a)}
    again = logprob_of_continuation_batch(ctx.model, ctx.tok, ctx.copy_q, ctx.copy_a, ctx.device)
    if again != baselines["induction_full"]["logprob_per_example"]:
        raise SanityError("unablated copying log-probabilities differ between two identical computations")
    log(f"A RQ1: copying acc={baselines['induction_full']['accuracy_mean']:.3f} "
        f"logprob={baselines['induction_full']['logprob_mean']:.3f}; arithmetic "
        f"acc={baselines['arithmetic_control']['accuracy_mean']:.3f} "
        f"logprob={baselines['arithmetic_control']['logprob_mean']:.3f}")

    # RQ0
    base_disc, eff_zero_disc = ctx.sweep("A_zero_discovery", disc_q, disc_a, "zero")
    base_disc_naive, eff_naive_disc = ctx.sweep("A_naive_discovery", disc_q, disc_a, "naive")
    if not np.allclose(base_disc, base_disc_naive):
        raise SanityError("baseline depends on the ablation method (zero vs naive)")
    d_correct = per_head_delta_means(base_disc, eff_zero_disc)
    d_naive = per_head_delta_means(base_disc, eff_naive_disc)
    cv = np.array([d_correct[h] for h in ctx.all_heads])
    nv = np.array([d_naive[h] for h in ctx.all_heads])
    top_c = set(sorted(ctx.all_heads, key=lambda h: d_correct[h], reverse=True)[:TOP_K])
    top_n = set(sorted(ctx.all_heads, key=lambda h: d_naive[h], reverse=True)[:TOP_K])
    rq0 = {"pearson_r": float(np.corrcoef(cv, nv)[0, 1]),
           "spearman_rho": spearman_rank_correlation(d_correct, d_naive),
           "mean_abs_delta_diff": float(np.mean(np.abs(cv - nv))),
           "top5_head_overlap": len(top_c & top_n),
           "top5_correct": [list(h) for h in top_c], "top5_naive": [list(h) for h in top_n],
           "per_head_delta_correct": jsonable_head_dict(d_correct),
           "per_head_delta_naive": jsonable_head_dict(d_naive)}
    log(f"A RQ0: Pearson r={rq0['pearson_r']:.3f} Spearman={rq0['spearman_rho']:.3f} "
        f"top-5 overlap={rq0['top5_head_overlap']}/{TOP_K}")

    # RQ2 under zero
    base_held, eff_held = ctx.sweep("A_zero_heldout", held_q, held_a, "zero")
    base_ctrl, eff_ctrl = ctx.sweep("A_zero_arith", ctx.arith_q, ctx.arith_a, "zero")
    d_held = per_head_delta_means(base_held, eff_held)
    d_ctrl = per_head_delta_means(base_ctrl, eff_ctrl)
    log("A RQ2 (zero):")
    rq2 = rq2_statistics(ctx.all_heads, ctx.num_heads, d_correct, d_held, d_ctrl,
                         per_head_delta_arrays(base_held, eff_held))

    # RQ2 under mean, and zero vs mean
    means = stable_means(ctx.ablator, ctx.work, "A_means", disc_q, disc_a)
    base_disc_m, eff_disc_m = ctx.sweep("A_mean_discovery", disc_q, disc_a, "mean", means=means)
    base_held_m, eff_held_m = ctx.sweep("A_mean_heldout", held_q, held_a, "mean", means=means)
    base_ctrl_m, eff_ctrl_m = ctx.sweep("A_mean_arith", ctx.arith_q, ctx.arith_a, "mean", means=means)
    if not np.allclose(base_disc_m, base_disc):
        raise SanityError("baseline depends on the ablation method (zero vs mean)")
    m_disc = per_head_delta_means(base_disc_m, eff_disc_m)
    m_held = per_head_delta_means(base_held_m, eff_held_m)
    m_ctrl = per_head_delta_means(base_ctrl_m, eff_ctrl_m)
    log("A RQ2 (mean):")
    rq2_mean = rq2_statistics(ctx.all_heads, ctx.num_heads, m_disc, m_held, m_ctrl,
                              per_head_delta_arrays(base_held_m, eff_held_m))
    zero_c = [tuple(h) for h in rq2["candidate_heads"]]
    mean_c = [tuple(h) for h in rq2_mean["candidate_heads"]]
    zv = np.array([d_correct[h] for h in ctx.all_heads])
    mv = np.array([m_disc[h] for h in ctx.all_heads])
    mean_vs_zero = {"pearson_r_discovery": float(np.corrcoef(zv, mv)[0, 1]),
                    "spearman_rho_discovery": spearman_rank_correlation(d_correct, m_disc),
                    "top5_overlap_with_zero_candidates": len(set(zero_c) & set(mean_c))}
    under_zero = mean_effect_for_head_set(d_held, zero_c)
    under_mean = mean_effect_for_head_set(m_held, zero_c)
    zero_under_mean = {
        "heads": [list(h) for h in zero_c],
        "heldout_delta_under_zero": {head_key(h): d_held[h] for h in zero_c},
        "heldout_delta_under_mean": {head_key(h): m_held[h] for h in zero_c},
        "heldout_delta_under_zero_mean_over_candidates": under_zero,
        "heldout_delta_under_mean_mean_over_candidates": under_mean,
        "fraction_of_zero_effect_kept_under_mean": under_mean / under_zero if under_zero != 0 else None,
    }
    log(f"A zero vs mean: r={mean_vs_zero['pearson_r_discovery']:.3f} overlap="
        f"{mean_vs_zero['top5_overlap_with_zero_candidates']}/{TOP_K}; zero-selected keep "
        f"{under_mean:.4f} of {under_zero:.4f} nats under mean")

    results = {
        "config": ctx.config("A", t0, {
            "n_induction_total": len(ctx.copy_q), "n_induction_discovery": len(disc_q),
            "n_induction_heldout": len(held_q), "n_arithmetic_control": len(ctx.arith_q),
            "arithmetic_max_operand": ARITH_MAX_OPERAND, "ablation_baseline": "mean",
            "sanity": {"gpt2_reproduction": ctx.gpt2_sanity,
                       "unablated_copying_logprobs_computed_twice_identical": True,
                       "baseline_identical_across_methods": True}}),
        "baselines": baselines,
        "rq0_naive_vs_correct": rq0,
        "rq2_candidate_vs_controls": {**rq2, "per_head_delta_discovery": jsonable_head_dict(d_correct),
                                      "per_head_delta_heldout": jsonable_head_dict(d_held),
                                      "per_head_delta_control": jsonable_head_dict(d_ctrl)},
        "mean_ablation": {
            "reference_split": "induction_discovery",
            "reference_positions": "all non-padding token positions",
            "mean_vs_zero": mean_vs_zero,
            "zero_selected_under_mean": zero_under_mean,
            "rq2_candidate_vs_controls": {**rq2_mean, "per_head_delta_discovery": jsonable_head_dict(m_disc),
                                          "per_head_delta_heldout": jsonable_head_dict(m_held),
                                          "per_head_delta_control": jsonable_head_dict(m_ctrl)},
        },
    }
    return results


# ---------------------------------------------------------------------------
# step B: C1 partitions and C2 sequence control

def c1_partitions(copy_arrays, delta_arith, all_heads, num_heads, primary_cands, random_draws, n):
    """C1 as in run_camera_ready_robustness.run(), on per-example copying
    Delta arrays over all n examples and per-head arithmetic Delta."""
    half = n // 2
    partitions = []
    for i in range(N_PARTITIONS):
        perm = np.random.default_rng(PARTITION_SEED_BASE + i).permutation(n)
        disc_idx, held_idx = perm[:half], perm[half:]
        d_disc = {h: float(copy_arrays[h][disc_idx].mean()) for h in all_heads}
        d_held = {h: float(copy_arrays[h][held_idx].mean()) for h in all_heads}
        cands = sorted(all_heads, key=lambda h: d_disc[h], reverse=True)[:TOP_K]
        cand_held = mean_effect_for_head_set(d_held, cands)
        rand_held = [mean_effect_for_head_set(d_held, d) for d in random_draws]
        layer_draws = sample_layer_matched_head_sets(cands, num_heads, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED + 1)
        layer_held = [mean_effect_for_head_set(d_held, d) for d in layer_draws]
        spec = specificity_statistic(d_held, delta_arith, cands)
        spec_rand = [specificity_statistic(d_held, delta_arith, d) for d in random_draws]
        partitions.append({
            "seed": PARTITION_SEED_BASE + i,
            "candidate_heads": [list(h) for h in cands],
            "overlap_with_primary_candidates": len(set(cands) & set(primary_cands)),
            "candidate_heldout_delta": cand_held,
            "random_control_mean": float(np.mean(rand_held)),
            "p_random": empirical_percentile(cand_held, rand_held),
            "layer_matched_control_mean": float(np.mean(layer_held)),
            "p_layer_matched": empirical_percentile(cand_held, layer_held),
            "rank_stability_spearman": spearman_rank_correlation(d_disc, d_held),
            "arith_specificity": spec,
            "p_arith_specificity": empirical_percentile(spec, spec_rand),
        })
        p = partitions[-1]
        log(f"B C1 partition {i}: cands={cands} held={cand_held:.3f} p_rand={p['p_random']:.3f} "
            f"p_layer={p['p_layer_matched']:.3f} p_spec={p['p_arith_specificity']:.3f}")

    def summary(key):
        v = np.array([p[key] for p in partitions], dtype=float)
        return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}

    counts = Counter(head_key(h) for p in partitions for h in p["candidate_heads"])
    return {
        "n_partitions": N_PARTITIONS,
        "partition_seeds": [PARTITION_SEED_BASE + i for i in range(N_PARTITIONS)],
        "split": "random permutation of the 200 copying examples; first 100 discovery, last 100 held-out",
        "primary_candidates": [list(h) for h in primary_cands],
        "candidate_heldout_delta": summary("candidate_heldout_delta"),
        "rank_stability_spearman": summary("rank_stability_spearman"),
        "arith_specificity": summary("arith_specificity"),
        "n_partitions_p_random_le_0.05": sum(p["p_random"] <= 0.05 for p in partitions),
        "n_partitions_p_layer_matched_le_0.05": sum(p["p_layer_matched"] <= 0.05 for p in partitions),
        "n_partitions_p_arith_specificity_le_0.05": sum(p["p_arith_specificity"] <= 0.05 for p in partitions),
        "p_arith_specificity": summary("p_arith_specificity"),
        "overlap_with_primary_candidates": summary("overlap_with_primary_candidates"),
        "overlap_with_primary_counts": dict(Counter(p["overlap_with_primary_candidates"] for p in partitions)),
        "head_selection_counts": dict(counts.most_common()),
        "partitions": partitions,
    }


def stage_b(ctx, a_res):
    t0 = time.time()
    n, half = len(ctx.copy_q), ctx.half
    rq2_saved = a_res["rq2_candidate_vs_controls"]
    mean_saved = a_res["mean_ablation"]["rq2_candidate_vs_controls"]

    # Zero sweeps: copying in the step-A batches (discovery, held-out), arithmetic, sequence.
    b_disc, e_disc = ctx.sweep("B_zero_copy_discovery", *ctx.disc, "zero")
    b_held, e_held = ctx.sweep("B_zero_copy_heldout", *ctx.held, "zero")
    copy_arrays = {h: np.concatenate([np.asarray(b_disc) - np.asarray(e_disc[h]),
                                      np.asarray(b_held) - np.asarray(e_held[h])]) for h in ctx.all_heads}
    b_ar, e_ar = ctx.sweep("B_zero_arith", ctx.arith_q, ctx.arith_a, "zero")
    delta_arith = per_head_delta_means(b_ar, e_ar)

    # Sanity: the original partition reproduces the step-A file.
    worst, bad = 0.0, []
    for split, idx in (("per_head_delta_discovery", slice(0, half)), ("per_head_delta_heldout", slice(half, n))):
        rec = {head_key(h): float(copy_arrays[h][idx].mean()) for h in ctx.all_heads}
        w, b = compare_per_head(rec, rq2_saved[split], B_SANITY_TOL)
        worst, bad = max(worst, w), bad + [f"{split}:{k}" for k in b]
    w, b = compare_per_head(jsonable_head_dict(delta_arith), rq2_saved["per_head_delta_control"], B_SANITY_TOL)
    worst, bad = max(worst, w), bad + [f"control:{k}" for k in b]
    log(f"B sanity: max |recomputed - step A| per-head Delta = {worst:.2e}")
    if bad:
        raise SanityError(f"step B does not reproduce step A ({worst:.2e} > {B_SANITY_TOL}) at {bad[:10]}")

    random_draws = sample_random_head_sets(ctx.all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
    primary_cands = [tuple(h) for h in rq2_saved["candidate_heads"]]
    c1 = c1_partitions(copy_arrays, delta_arith, ctx.all_heads, ctx.num_heads, primary_cands, random_draws, n)

    # C2
    seq_q, seq_a, seq_fam = get_sequence_continuation_tasks(ctx.tok)
    if len(seq_q) != ctx.spec["n_sequence"]:
        raise SanityError(f"sequence control has N = {len(seq_q)}, pre-spec says {ctx.spec['n_sequence']}")
    seq_acc = teacher_forced_exact_match_batch(ctx.model, ctx.tok, seq_q, seq_a, ctx.device)
    seq_lp = logprob_of_continuation_batch(ctx.model, ctx.tok, seq_q, seq_a, ctx.device)
    fam = Counter(seq_fam)
    seq_baseline = {
        "n": len(seq_q), "family_counts": dict(fam),
        "accuracy_mean": float(np.mean(seq_acc)), "logprob_mean": float(np.mean(seq_lp)),
        "by_family": {f: {"n": fam[f],
                          "accuracy_mean": float(np.mean([a for a, ff in zip(seq_acc, seq_fam) if ff == f])),
                          "logprob_mean": float(np.mean([v for v, ff in zip(seq_lp, seq_fam) if ff == f]))}
                      for f in fam},
        "question_token_lengths": dict(Counter(len(ctx.tok(q)["input_ids"]) for q in seq_q)),
        "copying_question_token_lengths": dict(Counter(len(ctx.tok(q)["input_ids"]) for q in ctx.copy_q)),
    }
    log(f"B C2 sequence baseline: n={len(seq_q)} {dict(fam)} acc={seq_baseline['accuracy_mean']:.3f} "
        f"logprob={seq_baseline['logprob_mean']:.3f}")
    b_seq, e_seq = ctx.sweep("B_zero_sequence", seq_q, seq_a, "zero")
    delta_seq = per_head_delta_means(b_seq, e_seq)
    d_held_primary = {h: rq2_saved["per_head_delta_heldout"][head_key(h)] for h in ctx.all_heads}
    c2_primary = contrast_vs_random(d_held_primary, delta_seq, primary_cands, random_draws)
    c2_primary["candidates"] = [list(h) for h in primary_cands]
    c2_primary["arith_reference_specificity_p"] = rq2_saved["specificity"]["empirical_p_candidate_beats_random"]

    means = stable_means(ctx.ablator, ctx.work, "B_means", *ctx.disc)
    b_seq_m, e_seq_m = ctx.sweep("B_mean_sequence", seq_q, seq_a, "mean", means=means)
    delta_seq_m = per_head_delta_means(b_seq_m, e_seq_m)
    m_held = {h: mean_saved["per_head_delta_heldout"][head_key(h)] for h in ctx.all_heads}
    mean_cands = [tuple(h) for h in mean_saved["candidate_heads"]]
    c2_secondary = contrast_vs_random(m_held, delta_seq_m, mean_cands, random_draws)
    c2_secondary["candidates"] = [list(h) for h in mean_cands]
    c2_secondary["ablation"] = "mean (reference means: copying discovery split, all non-padding positions)"
    c2_secondary["per_head_delta_sequence_control"] = jsonable_head_dict(delta_seq_m)
    log(f"B C2: zero spec={c2_primary['candidate_specificity']:.3f} "
        f"p={c2_primary['empirical_p_candidate_beats_random']:.3f}; mean spec="
        f"{c2_secondary['candidate_specificity']:.3f} p={c2_secondary['empirical_p_candidate_beats_random']:.3f}")

    return {
        "config": ctx.config("B", t0, {
            "seeds_partition_base": PARTITION_SEED_BASE,
            "n_copying": n, "n_arithmetic": len(ctx.arith_q), "n_sequence_control": len(seq_q),
            "ablation": "zero (pre-projection) unless stated",
            "copying_sweep_batches": "discovery (examples 0-99) and held-out (100-199), as in step A",
            "sanity_max_abs_dev_vs_step_a": worst, "sanity_tolerance": B_SANITY_TOL,
            "sequence_control_note": ("SmolLM2 splits every numeral, so its sequence control has 37 items and no "
                                      "numerals; reported as reduced, weaker evidence (pre-spec)")
            if ctx.key == "smollm2-360m" else None}),
        "c1_partition_sensitivity": c1,
        "c2_sequence_control": {"baseline": seq_baseline, "primary_zero_candidates": c2_primary,
                                "secondary_mean_candidates": c2_secondary,
                                "per_head_delta_sequence_control_zero": jsonable_head_dict(delta_seq)},
    }


# ---------------------------------------------------------------------------
# step C: resample ablation

def resample_one_seed(ctx, seed, sigs, split_ids, zero_cands, mean_cands, zero_saved, mean_saved):
    """As run_resample_copying.run_one_seed(), with checkpointed sweeps."""
    sources = match_resample_sources(sigs, split_ids, np.random.default_rng(seed))
    out = {"source_seed": seed}
    deltas = {}
    for name, sid in (("discovery", 0), ("heldout", 1)):
        idx = [i for i in range(len(ctx.copy_q)) if split_ids[i] == sid and sources[i] is not None]
        excluded = [i for i in range(len(ctx.copy_q)) if split_ids[i] == sid and sources[i] is None]
        tq, ta = [ctx.copy_q[i] for i in idx], [ctx.copy_a[i] for i in idx]
        sq, sa = [ctx.copy_q[sources[i]] for i in idx], [ctx.copy_a[sources[i]] for i in idx]
        t_ids, t_mask, t_spans = _build_batch(ctx.tok, tq, ta, ctx.device)
        s_ids, s_mask, s_spans = _build_batch(ctx.tok, sq, sa, ctx.device)
        if t_ids.shape != s_ids.shape or not torch.equal(t_mask, s_mask) or t_spans != s_spans:
            raise SanityError("(iii) resample source and target batches are not token-aligned")
        source = capture_out_proj_inputs(ctx.model, s_ids, s_mask)
        base, eff = ctx.sweep(f"C_resample_s{seed}_{name}", tq, ta, "resample", source=source,
                              data_key=data_sha256(tq, ta, sq, sa))
        deltas[name] = {h: np.asarray(base) - np.asarray(v) for h, v in eff.items()}
        out[f"n_{name}"] = len(idx)
        out[f"excluded_{name}"] = excluded
        log(f"C seed {seed} {name}: n={len(idx)} excluded={excluded}")
        del source
    d_disc = {h: float(v.mean()) for h, v in deltas["discovery"].items()}
    d_held = {h: float(v.mean()) for h, v in deltas["heldout"].items()}
    r1 = set_vs_controls(zero_cands, ctx.num_heads, ctx.all_heads, d_held, deltas["heldout"])
    res_cands = top_k(d_disc)
    r2 = set_vs_controls(res_cands, ctx.num_heads, ctx.all_heads, d_held, deltas["heldout"])
    r2["rank_stability_spearman"] = spearman_rank_correlation(d_disc, d_held)
    r2["overlap_with_zero_selected"] = len(set(res_cands) & set(zero_cands))
    r2["overlap_with_mean_selected"] = len(set(res_cands) & set(mean_cands))
    r3 = {}
    for split, d in (("heldout", d_held), ("discovery", d_disc)):
        for other, saved in (("zero", zero_saved), ("mean", mean_saved)):
            o = saved[split]
            r3[f"{split}_resample_vs_{other}"] = {"pearson": pearson(d, o, ctx.all_heads),
                                                  "spearman": spearman_rank_correlation(d, o),
                                                  "top5_overlap": len(set(top_k(d)) & set(top_k(o)))}
    log(f"C seed {seed}: R1 zero-selected held-out resample Delta={r1['heldout_delta_mean']:.4f} "
        f"p_rand={r1['random_control']['empirical_p']:.3f} p_layer={r1['layer_matched_control']['empirical_p']:.3f}; "
        f"R2 heads={res_cands} held={r2['heldout_delta_mean']:.4f}")
    out.update({"r1_zero_selected_under_resample": r1, "r2_resample_selected": r2, "r3_agreement": r3,
                "per_head_delta_discovery": jsonable_head_dict(d_disc),
                "per_head_delta_heldout": jsonable_head_dict(d_held)})
    return out


def stage_c(ctx, a_res):
    t0 = time.time()
    n, half = len(ctx.copy_q), ctx.half
    split_ids = [0] * half + [1] * (n - half)
    sigs = [copying_token_signature(ctx.tok, q, a) for q, a in zip(ctx.copy_q, ctx.copy_a)]
    for q, a, s in zip(ctx.copy_q, ctx.copy_a, sigs):
        if sum(s) != len(tokenize_qa(ctx.tok, q, a)[1]):
            raise SanityError(f"copying token signature does not match the tokenization of {q!r}")

    base = logprob_of_continuation_batch(ctx.model, ctx.tok, ctx.copy_q, ctx.copy_a, ctx.device)
    saved_base = a_res["baselines"]["induction_full"]["logprob_per_example"]
    base_dev = float(np.max(np.abs(np.array(base) - np.array(saved_base))))
    log(f"C sanity (ii): max |baseline - step A| = {base_dev:.2e}")
    if base_dev > C_BASELINE_TOL:
        raise SanityError(f"(ii) unablated copying log-probabilities differ from step A by {base_dev:.2e}")

    rq2 = a_res["rq2_candidate_vs_controls"]
    mrq2 = a_res["mean_ablation"]["rq2_candidate_vs_controls"]
    zero_cands = [tuple(h) for h in rq2["candidate_heads"]]
    mean_cands = [tuple(h) for h in mrq2["candidate_heads"]]

    def from_saved(d):
        return {h: d[head_key(h)] for h in ctx.all_heads}
    zero_saved = {"discovery": from_saved(rq2["per_head_delta_discovery"]),
                  "heldout": from_saved(rq2["per_head_delta_heldout"])}
    mean_saved = {"discovery": from_saved(mrq2["per_head_delta_discovery"]),
                  "heldout": from_saved(mrq2["per_head_delta_heldout"])}
    zero_effect = rq2["candidate_heldout_delta_mean"]

    self_dev = self_source_check(ctx.model, ctx.tok, ctx.device, *ctx.held, zero_cands)
    log(f"C sanity (i): max |Delta| resampling from the target itself = {self_dev:.2e}")
    if self_dev > C_SELF_SOURCE_TOL:
        raise SanityError(f"(i) self-source resampling changed log-probabilities by {self_dev:.2e}")

    runs = [resample_one_seed(ctx, s, sigs, split_ids, zero_cands, mean_cands, zero_saved, mean_saved)
            for s in (PRIMARY_SOURCE_SEED,) + tuple(SENSITIVITY_SOURCE_SEEDS)]
    primary, sens = runs[0], runs[1:]
    r1_vals = [r["r1_zero_selected_under_resample"]["heldout_delta_mean"] for r in runs]
    return {
        "config": ctx.config("C", t0, {
            "intervention": "pre-projection resample: head slice replaced at every position by its value on a "
                            "different same-split copying example with the same per-word token signature",
            "seeds_resample": {"bootstrap": 3, "primary_source": PRIMARY_SOURCE_SEED,
                               "sensitivity_sources": list(SENSITIVITY_SOURCE_SEEDS)},
            "n_copying": n,
            "signature_counts": {str(k): v for k, v in sorted(Counter(sigs).items(), key=lambda kv: -kv[1])},
            "sanity_baseline_max_abs_dev_vs_step_a": base_dev,
            "sanity_self_source_max_abs_delta": self_dev}),
        "reference": {
            "zero_selected_heads": [list(h) for h in zero_cands],
            "zero_selected_heldout_delta_under_zero": zero_effect,
            "mean_selected_heads": [list(h) for h in mean_cands],
            "reading_rule": "A: p_random > 0.05; B: p_random <= 0.05 and delta >= 0.5 * zero effect; C: otherwise",
        },
        "primary": primary,
        "r1_reading": reading(primary["r1_zero_selected_under_resample"], zero_effect),
        "r1_fraction_of_zero_effect_kept": (primary["r1_zero_selected_under_resample"]["heldout_delta_mean"]
                                            / zero_effect if zero_effect != 0 else None),
        "r4_source_sensitivity": {
            "runs": sens,
            "r1_heldout_delta_by_seed": dict(zip([r["source_seed"] for r in runs], r1_vals)),
            "r1_heldout_delta_range": [min(r1_vals), max(r1_vals)],
            "r1_reading_by_seed": {r["source_seed"]: reading(r["r1_zero_selected_under_resample"], zero_effect)
                                   for r in runs},
            "r2_heads_by_seed": {r["source_seed"]: r["r2_resample_selected"]["heads"] for r in runs},
        },
    }


# ---------------------------------------------------------------------------
# step D: arithmetic answer format

@torch.no_grad()
def format_diagnostic(model, tok, device, qs, ans):
    """As scripts/diagnose_arithmetic_format.diagnose(), on a loaded model."""
    ids, mask, spans = _build_batch(tok, qs, ans, device)
    logits = model(input_ids=ids, attention_mask=mask).logits
    first_ok = rest_ok = 0
    first_pred = {}
    for i, (start, end) in enumerate(spans):
        preds = [logits[i, k - 1].argmax().item() for k in range(start, end)]
        gold = [ids[i, k].item() for k in range(start, end)]
        first_ok += preds[0] == gold[0]
        rest_ok += preds[1:] == gold[1:]
        t = tok.convert_ids_to_tokens(preds[0])
        first_pred[t] = first_pred.get(t, 0) + 1
    unspaced = [(q, a.strip()) for q, a in zip(qs, ans) if is_valid_qa(tok, q, a.strip())]
    uq, ua = [q for q, _ in unspaced], [a for _, a in unspaced]
    em = teacher_forced_exact_match_batch(model, tok, uq, ua, device) if uq else []
    return {
        "n": len(qs),
        "example_answer_tokens": tok.tokenize(ans[0]),
        "example_unspaced_answer_tokens": tok.tokenize(ans[0].strip()),
        "first_answer_token_correct": int(first_ok),
        "remaining_answer_tokens_all_correct_given_gold_prefix": int(rest_ok),
        "top_first_position_argmax": sorted(first_pred.items(), key=lambda kv: -kv[1])[:5],
        "unspaced_answer_n_valid": len(uq),
        "unspaced_answer_exact_match": float(sum(em) / len(em)) if em else None,
    }


def stage_d(ctx, a_res):
    t0 = time.time()
    zero_saved = a_res["rq2_candidate_vs_controls"]
    mean_saved = a_res["mean_ablation"]["rq2_candidate_vs_controls"]
    zero_cands = [tuple(h) for h in zero_saved["candidate_heads"]]
    mean_cands = [tuple(h) for h in mean_saved["candidate_heads"]]
    aq, aa = ctx.arith_q, ctx.arith_a
    means = stable_means(ctx.ablator, ctx.work, "D_means", *ctx.disc)

    # Sanity: original format reproduces step A.
    orig_lp = float(np.mean(logprob_of_continuation_batch(ctx.model, ctx.tok, aq, aa, ctx.device)))
    saved_lp = a_res["baselines"]["arithmetic_control"]["logprob_mean"]
    devs = [abs(orig_lp - saved_lp)]
    for h in zero_cands:
        devs.append(abs(single_head_delta(ctx.ablator, ctx.model, ctx.tok, ctx.device, aq, aa, h, "head_ablation")
                        - zero_saved["per_head_delta_control"][head_key(h)]))
    for h in mean_cands:
        devs.append(abs(single_head_delta(ctx.ablator, ctx.model, ctx.tok, ctx.device, aq, aa, h, "mean_ablation",
                                          means) - mean_saved["per_head_delta_control"][head_key(h)]))
    max_dev = max(devs)
    log(f"D sanity: original-format baseline {orig_lp:.4f} (step A {saved_lp:.4f}); max dev = {max_dev:.2e}")
    if max_dev > D_SANITY_TOL:
        raise SanityError(f"step D does not reproduce step A's arithmetic numbers ({max_dev:.2e} > {D_SANITY_TOL})")

    diag = format_diagnostic(ctx.model, ctx.tok, ctx.device, aq, aa)
    pairs = [(q, a.strip()) for q, a in zip(aq, aa) if is_valid_qa(ctx.tok, q, a.strip())]
    cq, ca = [q for q, _ in pairs], [a for _, a in pairs]
    acc = teacher_forced_exact_match_batch(ctx.model, ctx.tok, cq, ca, ctx.device)
    lp = logprob_of_continuation_batch(ctx.model, ctx.tok, cq, ca, ctx.device)
    nospace = {"n": len(cq), "n_dropped_invalid": len(aq) - len(cq), "accuracy_mean": float(np.mean(acc)),
               "logprob_mean": float(np.mean(lp)), "example": [cq[0], ca[0], ctx.tok.tokenize(ca[0])]}
    log(f"D no-space format: N={len(cq)} exact match={nospace['accuracy_mean']:.3f} "
        f"logprob={nospace['logprob_mean']:.3f}; first answer token correct "
        f"{diag['first_answer_token_correct']}/{diag['n']}")

    rescoring = None
    if ctx.spec["arith_rescoring"]:
        random_draws = sample_random_head_sets(ctx.all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
        rescoring = {}
        for label, method, m, cands, saved in (("zero", "zero", None, zero_cands, zero_saved),
                                                ("mean", "mean", means, mean_cands, mean_saved)):
            base, eff = ctx.sweep(f"D_{label}_arith_nospace", cq, ca, method, means=m)
            delta_ctrl = per_head_delta_means(base, eff)
            delta_held = {h: saved["per_head_delta_heldout"][head_key(h)] for h in ctx.all_heads}
            c = arith_contrast(delta_held, delta_ctrl, cands, random_draws)
            orig = {h: saved["per_head_delta_control"][head_key(h)] for h in ctx.all_heads}
            c["original_format_specificity"] = specificity_statistic(delta_held, orig, cands)
            c["original_format_specificity_p"] = saved["specificity"]["empirical_p_candidate_beats_random"]
            c["pearson_r_original_vs_nospace_arith_delta"] = float(np.corrcoef(
                [orig[h] for h in ctx.all_heads], [delta_ctrl[h] for h in ctx.all_heads])[0, 1])
            c["per_head_delta_arith_nospace"] = jsonable_head_dict(delta_ctrl)
            rescoring[label] = c
            log(f"D [{label}] specificity: no-space {c['candidate_specificity']:.3f} "
                f"(p={c['empirical_p_candidate_beats_random']:.3f}) vs original "
                f"{c['original_format_specificity']:.3f}; r={c['pearson_r_original_vs_nospace_arith_delta']:.3f}")

    return {
        "config": ctx.config("D", t0, {
            "arithmetic_formats": {"primary": "original, answer ' <a+b>'",
                                   "secondary": "no leading space, answer '<a+b>'"},
            "mean_reference": "copying discovery split, all non-padding positions",
            "sanity_max_abs_dev_vs_step_a": max_dev, "sanity_tolerance": D_SANITY_TOL}),
        "original_format_baseline": {"accuracy_mean": a_res["baselines"]["arithmetic_control"]["accuracy_mean"],
                                     "logprob_mean": saved_lp},
        "nospace_format_baseline": nospace,
        "format_diagnostic": diag,
        "nospace_rescoring": rescoring,
    }


# ---------------------------------------------------------------------------
# summary across both models: Holm correction and the frozen decision rules

def shortcut_verdict(overlap, r):
    if overlap <= 2 and r < 0.5:
        return "generalizes"
    if overlap >= 4 or r >= 0.8:
        return "does not generalize"
    return "partial"


def summarize(per_model):
    """per_model: {model_key: {"A": step-A results, "C": step-C results,
    optionally "B", "D"}}. Applies the pre-spec's "What would change the
    conclusion" rules, with Holm correction across the models within each
    test family."""
    keys = sorted(per_model)
    raw = {
        "top5_vs_random": [per_model[k]["A"]["rq2_candidate_vs_controls"]["random_control_heldout_delta"]
                           ["empirical_p_candidate_beats_random"] for k in keys],
        "top5_vs_layer_matched": [per_model[k]["A"]["rq2_candidate_vs_controls"]
                                  ["layer_matched_control_heldout_delta"]
                                  ["empirical_p_candidate_beats_layer_matched"] for k in keys],
        "arith_specificity": [per_model[k]["A"]["rq2_candidate_vs_controls"]["specificity"]
                              ["empirical_p_candidate_beats_random"] for k in keys],
        "resample_r1_vs_random": [per_model[k]["C"]["primary"]["r1_zero_selected_under_resample"]
                                  ["random_control"]["empirical_p"] for k in keys],
    }
    adj = {fam: holm(ps) for fam, ps in raw.items()}
    out = {"models": keys, "alpha": 0.05,
           "holm": {fam: {k: {"p": raw[fam][i], "p_holm": adj[fam][i]} for i, k in enumerate(keys)}
                    for fam in raw},
           "per_model": {}}
    for i, k in enumerate(keys):
        a, c = per_model[k]["A"], per_model[k]["C"]
        rq0 = a["rq0_naive_vs_correct"]
        zum = a["mean_ablation"]["zero_selected_under_mean"]
        overlap_mean = a["mean_ablation"]["mean_vs_zero"]["top5_overlap_with_zero_candidates"]
        kept_mean = zum["fraction_of_zero_effect_kept_under_mean"]
        p_res = adj["resample_r1_vs_random"][i]
        triggers = {"mean_top5_shares_le_2_with_zero": overlap_mean <= 2,
                    "zero_selected_keep_lt_half_under_mean": kept_mean is not None and kept_mean < 0.5,
                    "zero_selected_resample_p_gt_0.05": p_res > 0.05}
        m = {
            "shortcut_confound": {"top5_overlap": rq0["top5_head_overlap"], "pearson_r": rq0["pearson_r"],
                                  "verdict": shortcut_verdict(rq0["top5_head_overlap"], rq0["pearson_r"])},
            "top5_vs_controls": {"p_random_holm": adj["top5_vs_random"][i],
                                 "p_layer_matched_holm": adj["top5_vs_layer_matched"][i],
                                 "heads_matter": adj["top5_vs_random"][i] <= 0.05
                                 and adj["top5_vs_layer_matched"][i] <= 0.05},
            "specificity_vs_arithmetic": {"p_holm": adj["arith_specificity"][i],
                                          "established": adj["arith_specificity"][i] <= 0.05},
            "replacement_value": {"mean_top5_overlap_with_zero": overlap_mean,
                                  "zero_selected_fraction_kept_under_mean": kept_mean,
                                  "zero_selected_resample_p_holm": p_res,
                                  "conditions": triggers,
                                  "changes_the_result": any(triggers.values())},
            "observed_for_predictions": {
                "P1_top5_overlap_and_r": [rq0["top5_head_overlap"], rq0["pearson_r"]],
                "P2_p_random_and_p_layer_raw": [raw["top5_vs_random"][i], raw["top5_vs_layer_matched"][i]],
                "P3_arith_specificity_p_raw": raw["arith_specificity"][i],
                "P4_mean_top5_overlap_with_zero": overlap_mean,
                "P5_fraction_kept_under_resample": c.get("r1_fraction_of_zero_effect_kept"),
                "P5_fraction_kept_under_mean": kept_mean,
                "P5_resample_vs_zero_and_mean_pearson_discovery": [
                    c["primary"]["r3_agreement"]["discovery_resample_vs_zero"]["pearson"],
                    c["primary"]["r3_agreement"]["discovery_resample_vs_mean"]["pearson"]],
            },
        }
        if "B" in per_model[k]:
            c2 = per_model[k]["B"]["c2_sequence_control"]
            m["supporting_sequence_control"] = {
                "n": c2["baseline"]["n"], "family_counts": c2["baseline"]["family_counts"],
                "p_zero_candidates": c2["primary_zero_candidates"]["empirical_p_candidate_beats_random"],
                "weaker_evidence": k == "smollm2-360m"}
        out["per_model"][k] = m
    verdicts = {name: [out["per_model"][k][name][field] for k in keys] for name, field in (
        ("shortcut_confound", "verdict"), ("top5_vs_controls", "heads_matter"),
        ("specificity_vs_arithmetic", "established"), ("replacement_value", "changes_the_result"))}
    out["model_dependence"] = {name: len(set(map(str, v))) > 1 for name, v in verdicts.items()}
    return out


def run_summary(out_dir):
    out_dir = Path(out_dir)
    per_model = {}
    for key in MODELS:
        files = {s: output_path(out_dir, key, s) for s in STAGES}
        missing = [str(files[s]) for s in ("A", "C") if not files[s].exists()]
        if missing:
            raise SystemExit(f"--summarize needs steps A and C of both models; missing {missing}")
        per_model[key] = {s: json.loads(p.read_text()) for s, p in files.items() if p.exists()}
    res = summarize(per_model)
    res["config"] = {"design": f"{PRESPEC} (What would change the conclusion)", **git_info(),
                     "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                     "inputs": {k: sorted(v) for k, v in per_model.items()},
                     "reading_notes": [
                         "Predictions 2-3 and their rules use the zero-selected heads (zero is primary).",
                         "'resample p' is R1 against random sets, primary source seed, as the camera-ready "
                         "reading rule; Holm-adjusted across the two models like every other family.",
                         "'keep < 50% under mean' is the zero-selected heads' mean held-out Delta under mean "
                         "ablation divided by the same under zero ablation."]}
    path = out_dir / "n1_summary.json"
    write_result(path, res)
    log(f"Saved {path}")
    print(json.dumps({k: res[k] for k in ("holm", "model_dependence")}, indent=2))


# ---------------------------------------------------------------------------
# status and main

def print_status(model_key, work_dir, out_dir):
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    n_layers = MODELS[model_key]["num_layers"]
    for stage in STAGES:
        p = output_path(out_dir, model_key, stage)
        print(f"step {stage}: {'DONE -> ' + str(p) if p.exists() else 'not finished'}")
    for stage, name in sweep_plan(model_key):
        if output_path(out_dir, model_key, stage).exists():
            continue
        d = work_dir / name
        n = len(list(d.glob("layer_*.npy"))) if d.exists() else 0
        print(f"  {name:28s} {n:2d}/{n_layers} layers")
    done, total = progress(work_dir, model_key, out_dir)
    print(f"overall: {done}/{total} layer-sweeps ({100 * done / total:.1f}%)")
    sessions = work_dir / "sessions.log"
    if sessions.exists():
        print(f"sessions so far: {len(sessions.read_text().splitlines())}")


def load_model(model_key):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = MODELS[model_key]
    # As ModelLoader on CPU (float32, default attention), pinned to the revision.
    tok = setup_tokenizer(AutoTokenizer.from_pretrained(spec["hf_id"], revision=spec["revision"]))
    model = AutoModelForCausalLM.from_pretrained(spec["hf_id"], revision=spec["revision"], dtype=torch.float32)
    model = model.to("cpu").eval()
    cfg = model.config
    if (cfg.num_hidden_layers, cfg.num_attention_heads) != (spec["num_layers"], spec["num_heads"]):
        raise SanityError(f"{model_key} has {cfg.num_hidden_layers} layers x {cfg.num_attention_heads} heads, "
                          f"pre-spec says {spec['num_layers']} x {spec['num_heads']}")
    return model, tok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--stages", default="ABCD", help="steps to run, in order (default ABCD)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--work-dir", default=None, help="checkpoint directory (default revision/n1_checkpoints/<model>)")
    ap.add_argument("--status", action="store_true", help="print progress and exit")
    ap.add_argument("--summarize", action="store_true", help="Holm correction and decision rules over both models")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    if args.summarize:
        return run_summary(args.out_dir)
    if not args.model:
        ap.error("--model is required")
    work_dir = Path(args.work_dir) if args.work_dir else WORK_ROOT / args.model
    out_dir = Path(args.out_dir)
    if args.status:
        return print_status(args.model, work_dir, out_dir)
    stages = [s for s in args.stages.upper() if s in STAGES]
    todo = [s for s in stages if not output_path(out_dir, args.model, s).exists()]
    if not todo:
        log(f"{args.model}: steps {''.join(stages)} are all finished; nothing to do")
        return

    t0 = time.time()
    check_versions()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = open_work_dir(work_dir, fingerprint(args.model))
    log(f"{args.model}: steps to run {''.join(todo)}; work dir {work_dir}; torch threads {torch.get_num_threads()}")

    sanity = gpt2_sanity()  # before the new model is loaded; stops on mismatch
    model, tok = load_model(args.model)
    session = Session(work_dir, args.model, out_dir)
    ctx = Ctx(args.model, model, tok, "cpu", work_dir, out_dir, session)
    ctx.gpt2_sanity = sanity
    log(f"{args.model}: {ctx.num_layers} layers x {ctx.num_heads} heads; copying N={len(ctx.copy_q)}, "
        f"arithmetic N={len(ctx.arith_q)}")

    a_path = output_path(out_dir, args.model, "A")
    a_res = json.loads(a_path.read_text()) if a_path.exists() else None
    for stage in stages:
        path = output_path(out_dir, args.model, stage)
        if path.exists():
            res = json.loads(path.read_text())
            if res["config"].get("revision") != MODELS[args.model]["revision"]:
                raise CheckpointMismatch(f"{path} was made from a different model revision")
            log(f"step {stage}: already finished ({path.name}), loaded")
        else:
            if stage != "A" and a_res is None:
                raise SystemExit(f"step {stage} needs step A's output {output_path(out_dir, args.model, 'A')}")
            log(f"step {stage}: start")
            res = {"A": lambda: stage_a(ctx), "B": lambda: stage_b(ctx, a_res),
                   "C": lambda: stage_c(ctx, a_res), "D": lambda: stage_d(ctx, a_res)}[stage]()
            write_result(path, res)
            log(f"step {stage}: saved {path}")
        if stage == "A":
            a_res = res
    log(f"{args.model}: done ({(time.time() - t0) / 3600:.2f} h this session)")


if __name__ == "__main__":
    main()
