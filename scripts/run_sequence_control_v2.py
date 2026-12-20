#!/usr/bin/env python3
"""
J4: format-matched sequence control with the extended v2 pool.
Design: revision/prespec/J4_qwen_sequence_control.md (pre-specified 2026-12-17).

Specificity of the saved copying candidates against the v2 sequence-continuation
control, computed exactly as C2 in scripts/run_camera_ready_robustness.py: zero
ablation (primary) and mean ablation (secondary, Qwen file only), plus a correct-only
subset and per-family deltas. Stops unless the saved copying baseline and candidate
held-out deltas reproduce within 1e-4.

  python scripts/run_sequence_control_v2.py --model Qwen/Qwen2.5-1.5B-Instruct
  python scripts/run_sequence_control_v2.py --model gpt2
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_camera_ready_robustness import contrast_vs_random, head_key  # noqa: E402
from scripts.run_neurips_experiments import (  # noqa: E402
    CONTROL_SAMPLING_SEED, INDUCTION_SEED, N_CONTROL_DRAWS, git_commit, jsonable_head_dict,
)
from src.ablation import ValidatedHeadAblator  # noqa: E402
from src.controls import sample_random_head_sets  # noqa: E402
from src.dataset import get_induction_tasks  # noqa: E402
from src.metrics import logprob_of_continuation_batch, teacher_forced_exact_match_batch  # noqa: E402
from src.model_loader import ModelLoader  # noqa: E402
from src.sequence_v2 import get_sequence_continuation_tasks_v2  # noqa: E402

TOL = 1e-4
SAVED_DIR = ROOT / "neurips" / "experiment_results"
OUT_DIR = ROOT / "revision" / "experiment_results"
CLOSE_ACC, CLOSE_LP = 0.90, -1.0
SOURCES = {
    "Qwen/Qwen2.5-1.5B-Instruct": ("qwen2.5-1.5b-instruct_meanablation_results.json",
                                   "qwen2.5-1.5b-instruct_sequence_control.json"),
    "gpt2": ("gpt2_results.json", "gpt2_sequence_control_v2.json"),
}


def per_head_mean_delta(base, effects, idx=None):
    b = np.asarray(base)
    out = {}
    for h, v in effects.items():
        d = b - np.asarray(v)
        out[h] = float(d[idx].mean()) if idx is not None else float(d.mean())
    return out


def heads_delta(ablator, qs, ans, heads, method, means=None):
    """Per-example delta for selected heads only (sanity reproduction)."""
    base = np.asarray(logprob_of_continuation_batch(ablator.model, ablator.tokenizer, qs, ans,
                                                    ablator.device))
    out = {}
    for (l, h) in heads:
        hd = ablator._register(l, h, method, means)
        try:
            abl = np.asarray(logprob_of_continuation_batch(ablator.model, ablator.tokenizer, qs, ans,
                                                           ablator.device))
        finally:
            hd.remove()
        out[(l, h)] = base - abl
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(SOURCES))
    args = ap.parse_args()
    saved_name, out_name = SOURCES[args.model]
    out_path = OUT_DIR / out_name
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    t0 = time.time()
    saved = json.load(open(SAVED_DIR / saved_name))
    zero_saved = saved["rq2_candidate_vs_controls"]
    mean_saved = saved.get("mean_ablation", {}).get("rq2_candidate_vs_controls")

    loader = ModelLoader(args.model, device="cpu")
    loader.load()
    model, tok = loader.get_model(), loader.get_tokenizer()
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(L) for h in range(H)]
    ablator = ValidatedHeadAblator(model, tok, "cpu")

    # ---- sanity: copying baseline and candidate held-out deltas ------------------
    copy_q, copy_a = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    half = len(copy_q) // 2
    checks = {}
    base_copy = np.asarray(logprob_of_continuation_batch(model, tok, copy_q, copy_a, "cpu"))
    dev = float(np.max(np.abs(base_copy - np.asarray(saved["baselines"]["induction_full"]["logprob_per_example"]))))
    checks["copying_baseline_max_absdev"] = dev
    print(f"sanity copying baseline dev {dev:.2e}", flush=True)
    if dev > TOL:
        raise SystemExit(f"SANITY FAIL copying baseline: {dev}")

    zero_cands = [tuple(h) for h in zero_saved["candidate_heads"]]
    _, zd = heads_delta(ablator, copy_q[half:], copy_a[half:], zero_cands, "head_ablation")
    dev = max(abs(float(zd[h].mean()) - zero_saved["per_head_delta_heldout"][head_key(h)]) for h in zero_cands)
    checks["zero_candidates_heldout_max_absdev"] = dev
    print(f"sanity zero candidates dev {dev:.2e}", flush=True)
    if dev > TOL:
        raise SystemExit(f"SANITY FAIL zero candidates: {dev}")

    means = None
    if mean_saved is not None:
        means = ablator.compute_head_means(copy_q[:half], copy_a[:half])
        mean_cands = [tuple(h) for h in mean_saved["candidate_heads"]]
        _, md = heads_delta(ablator, copy_q[half:], copy_a[half:], mean_cands, "mean_ablation", means)
        dev = max(abs(float(md[h].mean()) - mean_saved["per_head_delta_heldout"][head_key(h)]) for h in mean_cands)
        checks["mean_candidates_heldout_max_absdev"] = dev
        print(f"sanity mean candidates dev {dev:.2e}", flush=True)
        if dev > TOL:
            raise SystemExit(f"SANITY FAIL mean candidates: {dev}")

    # ---- v2 control data and baseline ----------------------------------------
    seq_q, seq_a, seq_fam = get_sequence_continuation_tasks_v2(tok)
    acc = np.asarray(teacher_forced_exact_match_batch(model, tok, seq_q, seq_a, "cpu"), dtype=float)
    lp = np.asarray(logprob_of_continuation_batch(model, tok, seq_q, seq_a, "cpu"))
    fams = Counter(seq_fam)
    baseline = {
        "n": len(seq_q), "family_counts": dict(fams),
        "accuracy_mean": float(acc.mean()), "logprob_mean": float(lp.mean()),
        "copying_reference": {"accuracy_mean": saved["baselines"]["induction_full"]["accuracy_mean"],
                              "logprob_mean": saved["baselines"]["induction_full"]["logprob_mean"]},
        "close_rule": f"accuracy >= {CLOSE_ACC} and logprob_mean >= {CLOSE_LP}",
        "close": bool(acc.mean() >= CLOSE_ACC and lp.mean() >= CLOSE_LP),
        "by_family": {f: {"n": fams[f],
                          "accuracy_mean": float(acc[[i for i, x in enumerate(seq_fam) if x == f]].mean()),
                          "logprob_mean": float(lp[[i for i, x in enumerate(seq_fam) if x == f]].mean())}
                      for f in fams},
        "examples": [[q, a, f] for q, a, f in list(zip(seq_q, seq_a, seq_fam))[::max(1, len(seq_q) // 8)]],
    }
    print(f"v2 control: n={len(seq_q)} acc={acc.mean():.3f} lp={lp.mean():.3f} close={baseline['close']}",
          flush=True)
    correct_idx = np.where(acc == 1.0)[0]

    random_draws = sample_random_head_sets(all_heads, 5, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)

    def analyse(method, cands, held_saved, means_=None):
        b, eff = ablator.compute_all_head_effects(seq_q, seq_a, method, means_)
        dev_b = float(np.max(np.abs(np.asarray(b) - lp)))
        if dev_b > TOL:
            raise SystemExit(f"SANITY FAIL sequence baseline inside sweep: {dev_b}")
        d_all = per_head_mean_delta(b, eff)
        held = {h: held_saved[head_key(h)] for h in all_heads}
        res = contrast_vs_random(held, d_all, cands, random_draws)
        res["candidates"] = [list(h) for h in cands]
        if len(correct_idx) > 0:
            d_c = per_head_mean_delta(b, eff, correct_idx)
            res["correct_only"] = contrast_vs_random(held, d_c, cands, random_draws)
            res["correct_only"]["n"] = int(len(correct_idx))
        res["per_family_candidate_sequence_delta"] = {
            f: float(np.mean([np.mean((np.asarray(b) - np.asarray(eff[h]))[[i for i, x in enumerate(seq_fam) if x == f]])
                              for h in cands]))
            for f in fams}
        res["per_head_delta_sequence_control"] = jsonable_head_dict(d_all)
        print(f"  {method}: S={res['candidate_specificity']:.3f} p={res['empirical_p_candidate_beats_random']:.3f}"
              f" ({time.time() - t0:.0f}s)", flush=True)
        return res

    result = {"design": "revision/prespec/J4_qwen_sequence_control.md (pre-specified 2026-12-17)",
              "sanity_checks": checks, "sequence_v2_baseline": baseline}
    result["zero"] = analyse("head_ablation", zero_cands, zero_saved["per_head_delta_heldout"])
    result["zero"]["arith_reference_specificity"] = zero_saved["specificity"]["candidate"]
    if mean_saved is not None:
        result["mean"] = analyse("mean_ablation", [tuple(h) for h in mean_saved["candidate_heads"]],
                                 mean_saved["per_head_delta_heldout"], means)
        result["mean"]["reference_means"] = "copying discovery split (first 100), all non-padding positions"

    z = result["zero"]
    result["predictions"] = (
        {"P1_zero_S_pos_p_le_0.05": bool(z["candidate_specificity"] > 0 and z["empirical_p_candidate_beats_random"] <= 0.05),
         "P2_baseline_close": baseline["close"]}
        if mean_saved is not None else
        {"P3_gpt2_unchanged_p_gt_0.05": bool(z["empirical_p_candidate_beats_random"] > 0.05)})
    result["config"] = {
        "model_name": args.model, "device": "cpu", "dtype": "float32",
        "saved_source": f"neurips/experiment_results/{saved_name}",
        "seeds": {"induction": INDUCTION_SEED, "control_sampling": CONTROL_SAMPLING_SEED},
        "n_control_draws": N_CONTROL_DRAWS,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "python": sys.version.split()[0], "git_commit": git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - t0, 1),
    }
    with open(out_path, "x") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out_path}")
    print(json.dumps(result["predictions"]))


if __name__ == "__main__":
    main()
