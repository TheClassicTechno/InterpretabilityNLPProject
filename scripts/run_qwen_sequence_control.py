#!/usr/bin/env python3
"""
Task 1: format-matched sequence-continuation control for Qwen2.5-1.5B-Instruct
(pre-spec: design/prespec_task1_qwen_control.md; modeled on C2 of
scripts/run_camera_ready_robustness.py). NOT RUN as of writing.

The GPT-2 control ("1 2 3 4 . 5 6 7" -> " 8") keeps only 37 examples under
Qwen's tokenizer, which splits " 8" into " " + "8". This script uses
get_qwen_sequence_continuation_tasks instead (92 examples, same template).

Order of work:
  1. Sanity checks, before any sweep (abort above 1e-3, flag above 1e-4):
     a. the saved copying baseline (exact match 0.990, log-prob -0.381766);
     b. re-applying the selection rule (top-5 on the saved discovery deltas)
        returns the saved zero and mean candidates;
     c. (full run only) held-out copying deltas of the 5 zero candidates
        (zero ablation) and of the 5 mean candidates (mean ablation) match
        the saved per-head held-out deltas.
  2. Unablated baseline on the sequence control, overall and per ordering.
  3. One zero-ablation and one mean-ablation sweep over all heads on the
     sequence control (mean reference: copying discovery split, all
     non-padding positions, as in the saved mean-ablation run).
  4. Specificity = saved copying held-out Delta minus sequence-control Delta,
     for the saved candidates, against the same 1,000 random 5-head sets
     (seed 42) with the same add-one empirical p-value
     (contrast_vs_random from run_camera_ready_robustness.py).
     Zero candidates under zero ablation; mean candidates under mean ablation.

Writes neurips/experiment_results/qwen2.5-1.5b-instruct_sequence_control.json
with mode "x" (refuses to overwrite). Saved result files are only read.

--smoke: proves the code path only. Ablates 2 heads that are not saved
candidates on 4 sequence examples; every other head's sequence Delta is a
0.0 placeholder, so its statistics are meaningless. Skips sanity check 1c.
Times a few unablated passes on the full task for a runtime estimate.
Must write outside the repository.
"""

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_camera_ready_robustness import contrast_vs_random, head_key  # noqa: E402
from scripts.run_neurips_experiments import (  # noqa: E402
    CONTROL_SAMPLING_SEED,
    INDUCTION_SEED,
    N_CONTROL_DRAWS,
    TOP_K,
    git_commit,
    jsonable_head_dict,
    per_head_delta_means,
)
from src.ablation import ValidatedHeadAblator  # noqa: E402
from src.controls import sample_random_head_sets  # noqa: E402
from src.dataset import get_induction_tasks, get_qwen_sequence_continuation_tasks  # noqa: E402
from src.metrics import logprob_of_continuation_batch, teacher_forced_exact_match_batch  # noqa: E402
from src.model_loader import PINNED_REVISIONS, ModelLoader  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RESULTS_DIR = REPO / "neurips" / "experiment_results"
SAVED_FILE = RESULTS_DIR / "qwen2.5-1.5b-instruct_meanablation_results.json"
DEFAULT_OUTPUT = RESULTS_DIR / "qwen2.5-1.5b-instruct_sequence_control.json"
SEQUENCE_SEED = 0
SANITY_FLAG_TOL = 1e-4
SANITY_ABORT_TOL = 1e-3
SMOKE_HEADS = [(0, 0), (27, 11)]
SMOKE_N_EXAMPLES = 4
SMOKE_TIMING_PASSES = 3


def head_effects(ablator, questions, answers, heads, method, means=None):
    """`ValidatedHeadAblator.compute_all_head_effects` restricted to `heads`
    (same hook registration, same log-prob function, same order). With
    every head it returns exactly what compute_all_head_effects returns."""
    baseline = logprob_of_continuation_batch(ablator.model, ablator.tokenizer, questions, answers, ablator.device)
    effects = {}
    for layer_idx, head_idx in heads:
        handle = ablator._register(layer_idx, head_idx, method, means)
        try:
            effects[(layer_idx, head_idx)] = logprob_of_continuation_batch(
                ablator.model, ablator.tokenizer, questions, answers, ablator.device)
        finally:
            handle.remove()
    return baseline, effects


def top_k_heads(per_head_delta, k=TOP_K):
    """The paper's selection rule: the k heads with the largest discovery Delta."""
    return sorted(per_head_delta, key=lambda h: per_head_delta[h], reverse=True)[:k]


def parse_head_dict(d):
    return {tuple(int(x) for x in key.split("_")): float(v) for key, v in d.items()}


def check(label, deviation, record):
    record[label] = deviation
    print(f"  sanity {label}: |dev| = {deviation:.2e}")
    if deviation > SANITY_ABORT_TOL:
        raise SystemExit(f"sanity check failed: {label} deviation {deviation} > {SANITY_ABORT_TOL}")
    if deviation > SANITY_FLAG_TOL:
        record.setdefault("flagged", []).append(label)
        print(f"  WARNING: {label} deviation exceeds {SANITY_FLAG_TOL} (below abort tolerance)")


def summarize_baseline(acc, lp, families):
    counts = Counter(families)
    return {
        "n": len(acc),
        "family_counts": dict(counts),
        "accuracy_mean": float(np.mean(acc)),
        "logprob_mean": float(np.mean(lp)),
        "by_family": {
            f: {"n": counts[f],
                "accuracy_mean": float(np.mean([a for a, ff in zip(acc, families) if ff == f])),
                "logprob_mean": float(np.mean([v for v, ff in zip(lp, families) if ff == f]))}
            for f in counts
        },
    }


def forward_passes_in_full_run(n_heads):
    """Batched forward passes a full run makes, by batch."""
    return {
        "copying_200_sanity_baseline": 2,                 # 1a: exact match + log-prob
        "copying_100_means": 1,                           # discovery-split reference means
        "copying_100_sanity_heldout": 2 * (1 + TOP_K),    # 1c: baseline + 5 heads, zero and mean
        "sequence_92_baseline": 2,                        # 2: exact match + log-prob
        "sequence_92_sweeps": 2 * (1 + n_heads),          # 3: baseline + every head, zero and mean
    }


def run(output_path: Path, smoke: bool):
    t0 = time.time()
    timings = {}
    if output_path.exists():  # fail before hours of compute; the write below also uses "x"
        raise SystemExit(f"output exists, refusing to overwrite: {output_path}")
    if smoke and (output_path.resolve() == REPO or REPO in output_path.resolve().parents):
        raise SystemExit(f"--smoke output must be outside the repository: {output_path}")

    saved = json.load(open(SAVED_FILE))
    zero_saved = saved["rq2_candidate_vs_controls"]
    mean_saved = saved["mean_ablation"]["rq2_candidate_vs_controls"]

    revision = PINNED_REVISIONS[MODEL]
    loader = ModelLoader(MODEL, device="cpu", revision=revision)  # the saved run: CPU, float32
    loader.load()
    model, tok, device = loader.get_model(), loader.get_tokenizer(), loader.get_device()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    num_layers, num_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(num_layers) for h in range(num_heads)]
    ablator = ValidatedHeadAblator(model, tok, device)
    timings["load"] = round(time.time() - t0, 1)

    # ---- 1. sanity checks ---------------------------------------------------
    t = time.time()
    sanity = {}
    copy_q, copy_a = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    half = len(copy_q) // 2
    copy_acc = teacher_forced_exact_match_batch(model, tok, copy_q, copy_a, device)
    copy_lp = logprob_of_continuation_batch(model, tok, copy_q, copy_a, device)
    base_saved = saved["baselines"]["induction_full"]
    if float(np.mean(copy_acc)) != base_saved["accuracy_mean"]:
        raise SystemExit(f"sanity check failed: copying exact match {np.mean(copy_acc)} != {base_saved['accuracy_mean']}")
    check("1a_copying_logprob_mean", abs(float(np.mean(copy_lp)) - base_saved["logprob_mean"]), sanity)

    zero_cands = [tuple(h) for h in zero_saved["candidate_heads"]]
    mean_cands = [tuple(h) for h in mean_saved["candidate_heads"]]
    for label, block, cands in (("zero", zero_saved, zero_cands), ("mean", mean_saved, mean_cands)):
        reselected = top_k_heads(parse_head_dict(block["per_head_delta_discovery"]))
        if reselected != cands:
            raise SystemExit(f"sanity check failed: top-{TOP_K} {label} discovery heads {reselected} != saved {cands}")
    sanity["1b_selection_rule_reproduces_saved_candidates"] = True
    if smoke and set(SMOKE_HEADS) & (set(zero_cands) | set(mean_cands)):
        raise SystemExit("smoke heads must not be saved candidate heads")

    means = ablator.compute_head_means(copy_q[:half], copy_a[:half])  # forward pass only
    if not smoke:
        held_q, held_a = copy_q[half:], copy_a[half:]
        for label, method, block, cands, ref in (
            ("1c_zero_candidates_heldout_delta", "head_ablation", zero_saved, zero_cands, None),
            ("1c_mean_candidates_heldout_delta", "mean_ablation", mean_saved, mean_cands, means),
        ):
            b, e = head_effects(ablator, held_q, held_a, cands, method, ref)
            got = per_head_delta_means(b, e)
            check(label, max(abs(got[h] - block["per_head_delta_heldout"][head_key(h)]) for h in cands), sanity)
    else:
        sanity["1c_skipped"] = "smoke run: no candidate head is ablated"
    timings["sanity"] = round(time.time() - t, 1)

    # ---- 2. sequence-control baseline ---------------------------------------
    t = time.time()
    seq_q, seq_a, seq_f = get_qwen_sequence_continuation_tasks(tok, seed=SEQUENCE_SEED)
    n_seq_full = len(seq_q)
    seq_acc = teacher_forced_exact_match_batch(model, tok, seq_q, seq_a, device)
    seq_lp = logprob_of_continuation_batch(model, tok, seq_q, seq_a, device)
    seq_baseline = summarize_baseline(seq_acc, seq_lp, seq_f)
    seq_baseline["question_token_lengths"] = dict(Counter(len(tok(q)["input_ids"]) for q in seq_q))
    seq_baseline["copying_question_token_lengths"] = dict(Counter(len(tok(q)["input_ids"]) for q in copy_q))
    seq_baseline["copying_reference"] = {"accuracy_mean": float(np.mean(copy_acc)),
                                         "logprob_mean": float(np.mean(copy_lp))}
    timings["sequence_baseline"] = round(time.time() - t, 1)
    print(f"  sequence baseline: n={len(seq_q)} acc={seq_baseline['accuracy_mean']:.3f} "
          f"logprob={seq_baseline['logprob_mean']:.3f}")

    runtime_estimate = None
    if smoke:
        pass_times = []
        for _ in range(SMOKE_TIMING_PASSES):  # unablated passes on the full task
            ts = time.time()
            logprob_of_continuation_batch(model, tok, seq_q, seq_a, device)
            pass_times.append(time.time() - ts)
        passes = forward_passes_in_full_run(len(all_heads))
        per_pass = float(np.median(pass_times))
        n_seq_passes = passes["sequence_92_baseline"] + passes["sequence_92_sweeps"]
        runtime_estimate = {
            "measured_unablated_pass_seconds_full_sequence_task": [round(x, 2) for x in pass_times],
            "median_pass_seconds": round(per_pass, 2),
            "forward_passes_in_full_run": passes,
            "sequence_passes": n_seq_passes,
            "estimated_sequence_seconds": round(n_seq_passes * per_pass),
            "measured_load_plus_sanity_1a_seconds": round(timings["load"] + timings["sanity"]),
            "note": "copying sanity passes (1c) are extra: 12 passes on 100 examples",
        }
        seq_q, seq_a, seq_f = seq_q[:SMOKE_N_EXAMPLES], seq_a[:SMOKE_N_EXAMPLES], seq_f[:SMOKE_N_EXAMPLES]

    # ---- 3. zero and mean sweeps on the sequence control --------------------
    t = time.time()
    swept = SMOKE_HEADS if smoke else all_heads
    print(f"  sweeps on the sequence control: {len(swept)} heads x {len(seq_q)} examples, zero and mean")
    b0, e0 = head_effects(ablator, seq_q, seq_a, swept, "head_ablation")
    bm, em = head_effects(ablator, seq_q, seq_a, swept, "mean_ablation", means)
    delta_seq_zero = per_head_delta_means(b0, e0)
    delta_seq_mean = per_head_delta_means(bm, em)
    if smoke:  # placeholders so the statistic code runs over every head
        for h in all_heads:
            delta_seq_zero.setdefault(h, 0.0)
            delta_seq_mean.setdefault(h, 0.0)
    timings["sweeps"] = round(time.time() - t, 1)

    # ---- 4. specificity against the same random draws -----------------------
    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
    zero_held = {h: zero_saved["per_head_delta_heldout"][head_key(h)] for h in all_heads}
    mean_held = {h: mean_saved["per_head_delta_heldout"][head_key(h)] for h in all_heads}
    zero_block = contrast_vs_random(zero_held, delta_seq_zero, zero_cands, random_draws)
    zero_block.update({"candidates": [list(h) for h in zero_cands], "ablation": "zero (pre-projection)",
                       "arith_reference_specificity_p": zero_saved["specificity"]["empirical_p_candidate_beats_random"]})
    mean_block = contrast_vs_random(mean_held, delta_seq_mean, mean_cands, random_draws)
    mean_block.update({"candidates": [list(h) for h in mean_cands],
                       "ablation": "mean (reference means: copying discovery split, all non-padding positions)",
                       "arith_reference_specificity_p": mean_saved["specificity"]["empirical_p_candidate_beats_random"]})
    for label, blk in (("zero", zero_block), ("mean", mean_block)):
        if not smoke:
            print(f"  {label}: spec={blk['candidate_specificity']:.3f} p={blk['empirical_p_candidate_beats_random']:.3f} "
                  f"seq-delta cand={blk['candidate_control_task_delta']:.3f}")

    results = {
        "config": {
            "model_name": MODEL, "revision": revision, "device": device, "dtype": str(model.dtype),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "design": "design/prespec_task1_qwen_control.md",
            "smoke": smoke,
            "seeds": {"induction": INDUCTION_SEED, "sequence_order": SEQUENCE_SEED,
                      "control_sampling": CONTROL_SAMPLING_SEED},
            "n_copying": len(copy_q), "n_sequence_control": len(seq_q), "n_sequence_control_available": n_seq_full,
            "heads_swept": len(swept), "top_k_candidates": TOP_K, "n_control_draws": N_CONTROL_DRAWS,
            "p_value": "add-one empirical: (1 + #draws >= candidate) / (1 + draws)",
            "targets": "saved per-head copying held-out Delta (zero: rq2_candidate_vs_controls; "
                       "mean: mean_ablation.rq2_candidate_vs_controls)",
            "sanity": sanity,
            "timings_seconds": timings,
            "wall_clock_seconds": None,
        },
        "sequence_control_baseline": seq_baseline,
        "zero_candidates_zero_ablation": zero_block,
        "mean_candidates_mean_ablation": mean_block,
        "per_head_delta_sequence_control_zero": jsonable_head_dict(delta_seq_zero),
        "per_head_delta_sequence_control_mean": jsonable_head_dict(delta_seq_mean),
    }
    if smoke:
        results["config"]["smoke_heads"] = [list(h) for h in SMOKE_HEADS]
        results["config"]["smoke_note"] = ("code-path check only: other heads' sequence Delta are 0.0 placeholders; "
                                           "the statistics in this file are meaningless")
        results["runtime_estimate"] = runtime_estimate
    results["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    with open(output_path, "x") as f:  # "x": never overwrite
        json.dump(results, f, indent=2)
    print(f"Saved {output_path} ({results['config']['wall_clock_seconds']} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="code-path check: 2 non-candidate heads, 4 examples; --output outside the repo")
    args = parser.parse_args()
    if args.smoke and args.output is None:
        parser.error("--smoke needs --output (a path outside the repository)")
    run(Path(args.output) if args.output else DEFAULT_OUTPUT, args.smoke)
