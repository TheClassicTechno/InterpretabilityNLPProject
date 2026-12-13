#!/usr/bin/env python3
"""
Response-period analysis R2 (pre-specified before running; design file kept private),
specified before running and reported regardless of outcome.

Qwen2.5 arithmetic specificity with the corrected answer format. The original
arithmetic answer " 24" is split by Qwen's tokenizer into a bare space plus
digits, and the model never predicts the bare space (0% exact match). Here the
same 200 questions are scored with the answer written without the leading
space ("24"). Per-head arithmetic effects are recomputed under zero and mean
ablation (reference means: copying discovery split, all non-padding positions,
exactly as in the submission). The copying side (held-out effects, candidates,
head controls) does not involve arithmetic and is read from the saved file.

Writes neurips/experiment_results/qwen2.5-1.5b-instruct_arith_corrected_format.json
and refuses to overwrite it. The original result files are only read.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_neurips_experiments import (  # noqa: E402
    ARITHMETIC_SEED,
    CONTROL_SAMPLING_SEED,
    INDUCTION_SEED,
    N_CONTROL_DRAWS,
    TOP_K,
    git_commit,
    jsonable_head_dict,
    per_head_delta_means,
)
from src.ablation import ValidatedHeadAblator  # noqa: E402
from src.controls import empirical_percentile, sample_random_head_sets, specificity_statistic  # noqa: E402
from src.dataset import get_arithmetic_control_tasks, get_induction_tasks  # noqa: E402
from src.metrics import (  # noqa: E402
    is_valid_qa,
    logprob_of_continuation_batch,
    teacher_forced_exact_match_batch,
)
from src.model_loader import ModelLoader  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SAVED = "qwen2.5-1.5b-instruct_meanablation_results.json"
SANITY_TOL = 1e-3
RESULTS_DIR = Path(__file__).resolve().parents[1] / "neurips" / "experiment_results"


def head_key(h):
    return f"{h[0]}_{h[1]}"


def single_head_delta(ablator, model, tokenizer, device, qs, ans, head, method, means=None):
    """Mean Delta (baseline - ablated) for one head, for the sanity check."""
    base = np.asarray(logprob_of_continuation_batch(model, tokenizer, qs, ans, device))
    handle = ablator._register(head[0], head[1], method, means)
    try:
        abl = np.asarray(logprob_of_continuation_batch(model, tokenizer, qs, ans, device))
    finally:
        handle.remove()
    return float(np.mean(base - abl))


def contrast(delta_held, delta_ctrl, candidates, random_draws):
    cand = specificity_statistic(delta_held, delta_ctrl, candidates)
    rand = [specificity_statistic(delta_held, delta_ctrl, d) for d in random_draws]
    return {
        "candidates": [list(h) for h in candidates],
        "candidate_specificity": cand,
        "random_specificity_mean": float(np.mean(rand)),
        "random_specificity_p5": float(np.percentile(rand, 5)),
        "random_specificity_p95": float(np.percentile(rand, 95)),
        "empirical_p_candidate_beats_random": empirical_percentile(cand, rand),
        "candidate_heldout_copying_delta": float(np.mean([delta_held[h] for h in candidates])),
        "candidate_arithmetic_delta": float(np.mean([delta_ctrl[h] for h in candidates])),
    }


def run(output_path: Path):
    t0 = time.time()
    saved = json.load(open(RESULTS_DIR / SAVED))
    zero_saved = saved["rq2_candidate_vs_controls"]
    mean_saved = saved["mean_ablation"]["rq2_candidate_vs_controls"]

    loader = ModelLoader(MODEL)
    loader.load()
    model, tokenizer, device = loader.get_model(), loader.get_tokenizer(), loader.get_device()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    num_layers, num_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(num_layers) for h in range(num_heads)]
    ablator = ValidatedHeadAblator(model, tokenizer, device)

    copy_q, copy_a = get_induction_tasks(tokenizer, n=200, seed=INDUCTION_SEED)
    half = len(copy_q) // 2
    means = ablator.compute_head_means(copy_q[:half], copy_a[:half])

    arith_q, arith_a = get_arithmetic_control_tasks(tokenizer, n=200, seed=ARITHMETIC_SEED, max_operand=20)
    zero_cands = [tuple(h) for h in zero_saved["candidate_heads"]]
    mean_cands = [tuple(h) for h in mean_saved["candidate_heads"]]

    # ---- sanity: original (spaced) format reproduces the saved values -------
    orig_lp = float(np.mean(logprob_of_continuation_batch(model, tokenizer, arith_q, arith_a, device)))
    saved_lp = saved["baselines"]["arithmetic_control"]["logprob_mean"]
    devs = [abs(orig_lp - saved_lp)]
    for h in zero_cands:
        devs.append(abs(single_head_delta(ablator, model, tokenizer, device, arith_q, arith_a, h, "head_ablation")
                        - zero_saved["per_head_delta_control"][head_key(h)]))
    for h in mean_cands:
        devs.append(abs(single_head_delta(ablator, model, tokenizer, device, arith_q, arith_a, h, "mean_ablation", means)
                        - mean_saved["per_head_delta_control"][head_key(h)]))
    max_dev = max(devs)
    print(f"  sanity: original-format baseline {orig_lp:.4f} (saved {saved_lp:.4f}); "
          f"max |recomputed - saved| = {max_dev:.2e}")
    if max_dev > SANITY_TOL:
        raise SystemExit(f"sanity check failed: {max_dev} > {SANITY_TOL}")

    # ---- corrected format: answer without the leading space ----------------
    pairs = [(q, a.strip()) for q, a in zip(arith_q, arith_a) if is_valid_qa(tokenizer, q, a.strip())]
    cq, ca = [q for q, _ in pairs], [a for _, a in pairs]
    acc = teacher_forced_exact_match_batch(model, tokenizer, cq, ca, device)
    lp = logprob_of_continuation_batch(model, tokenizer, cq, ca, device)
    baseline = {
        "n": len(cq),
        "n_dropped_invalid": len(arith_q) - len(cq),
        "accuracy_mean": float(np.mean(acc)),
        "logprob_mean": float(np.mean(lp)),
        "example": [cq[0], ca[0], tokenizer.tokenize(ca[0])],
    }
    print(f"  corrected format: N={len(cq)} exact match={baseline['accuracy_mean']:.3f} "
          f"log-prob={baseline['logprob_mean']:.3f}")

    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
    out = {}
    for label, method, m, cands, held_saved, orig_ctrl in (
        ("zero", "head_ablation", None, zero_cands, zero_saved["per_head_delta_heldout"], zero_saved["per_head_delta_control"]),
        ("mean", "mean_ablation", means, mean_cands, mean_saved["per_head_delta_heldout"], mean_saved["per_head_delta_control"]),
    ):
        print(f"  [{label}] sweep over {len(all_heads)} heads on corrected arithmetic...")
        base, eff = ablator.compute_all_head_effects(cq, ca, method, m)
        delta_ctrl = per_head_delta_means(base, eff)
        delta_held = {h: held_saved[head_key(h)] for h in all_heads}
        c = contrast(delta_held, delta_ctrl, cands, random_draws)
        orig = {h: orig_ctrl[head_key(h)] for h in all_heads}
        c["original_format_specificity"] = specificity_statistic(delta_held, orig, cands)
        c["pearson_r_original_vs_corrected_arith_delta"] = float(np.corrcoef(
            [orig[h] for h in all_heads], [delta_ctrl[h] for h in all_heads])[0, 1])
        c["per_head_delta_arith_corrected"] = jsonable_head_dict(delta_ctrl)
        out[label] = c
        print(f"  [{label}] specificity: corrected {c['candidate_specificity']:.3f} "
              f"(p={c['empirical_p_candidate_beats_random']:.3f}) vs original {c['original_format_specificity']:.3f}; "
              f"r(orig, corrected arith delta)={c['pearson_r_original_vs_corrected_arith_delta']:.3f}")

    results = {
        "config": {
            "model_name": MODEL,
            "device": device,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "git_commit": git_commit(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "design": "NAACL/rebuttal/prespec_response_period.md (R2), pre-specified",
            "arithmetic_format": "answer without leading space ('24' instead of ' 24')",
            "mean_reference": "copying discovery split, all non-padding positions (as in the submission)",
            "seeds": {"induction": INDUCTION_SEED, "arithmetic": ARITHMETIC_SEED,
                      "control_sampling": CONTROL_SAMPLING_SEED},
            "n_control_draws": N_CONTROL_DRAWS,
            "sanity_max_abs_dev_vs_saved": max_dev,
            "wall_clock_seconds": None,
        },
        "corrected_arithmetic_baseline": baseline,
        "original_arithmetic_baseline": {"accuracy_mean": saved["baselines"]["arithmetic_control"]["accuracy_mean"],
                                         "logprob_mean": saved_lp},
        "specificity": out,
    }
    results["config"]["wall_clock_seconds"] = round(time.time() - t0, 2)
    with open(output_path, "x") as f:  # "x": never overwrite
        json.dump(results, f, indent=2)
    print(f"Saved {output_path} ({results['config']['wall_clock_seconds']} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(RESULTS_DIR / "qwen2.5-1.5b-instruct_arith_corrected_format.json"))
    args = parser.parse_args()
    run(Path(args.output))
