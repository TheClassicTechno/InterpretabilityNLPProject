#!/usr/bin/env python3
"""
Response-period analysis R1 (pre-specified before running; design file kept private),
specified before running and reported regardless of outcome.

Specificity with equal sample sizes. The copying term uses the saved held-out
copying effects (N = 100); each control task (arithmetic N = 200, ordered
sequence N = 129) is recomputed per example and subsampled without
replacement to N = 100. Primary: one subsample (seed 2000). Sensitivity:
100 subsamples (seeds 2000-2099). Zero-ablation (pre-projection) throughout.

Writes neurips/experiment_results/<model>_equal_n_specificity.json and refuses
to overwrite it. The original result files are only read.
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
    N_CONTROL_DRAWS,
    TOP_K,
    git_commit,
    per_head_delta_arrays,
)
from src.ablation import ValidatedHeadAblator  # noqa: E402
from src.controls import (  # noqa: E402
    empirical_percentile,
    sample_random_head_sets,
    specificity_statistic,
)
from src.dataset import get_arithmetic_control_tasks, get_sequence_continuation_tasks  # noqa: E402
from src.model_loader import ModelLoader  # noqa: E402

N_EQUAL = 100
SUBSAMPLE_SEED_BASE = 2000
N_SUBSAMPLES = 100
SANITY_TOL = 1e-4
RESULTS_DIR = Path(__file__).resolve().parents[1] / "neurips" / "experiment_results"


def head_key(h):
    return f"{h[0]}_{h[1]}"


def contrast(delta_held, delta_ctrl, candidates, random_draws):
    """Candidate specificity, its random head-set null, and the Monte Carlo p."""
    cand = specificity_statistic(delta_held, delta_ctrl, candidates)
    rand = [specificity_statistic(delta_held, delta_ctrl, d) for d in random_draws]
    return {
        "candidate_specificity": cand,
        "random_specificity_mean": float(np.mean(rand)),
        "random_specificity_p5": float(np.percentile(rand, 5)),
        "random_specificity_p95": float(np.percentile(rand, 95)),
        "empirical_p_candidate_beats_random": empirical_percentile(cand, rand),
    }


def subsample(arrays, baseline, idx, all_heads):
    """Per-head mean Delta and mean unablated log-prob over the examples in idx."""
    return ({h: float(arrays[h][idx].mean()) for h in all_heads},
            float(np.asarray(baseline)[idx].mean()))


def run(model_name: str, output_path: Path):
    t0 = time.time()
    primary = json.load(open(RESULTS_DIR / f"{model_name}_results.json"))
    robust = json.load(open(RESULTS_DIR / f"{model_name}_camera_ready_robustness.json"))
    rq2 = primary["rq2_candidate_vs_controls"]

    loader = ModelLoader(model_name)
    loader.load()
    model, tokenizer, device = loader.get_model(), loader.get_tokenizer(), loader.get_device()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    num_layers, num_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(num_layers) for h in range(num_heads)]

    arith_q, arith_a = get_arithmetic_control_tasks(tokenizer, n=200, seed=ARITHMETIC_SEED, max_operand=20)
    seq_q, seq_a, _ = get_sequence_continuation_tasks(tokenizer)
    ablator = ValidatedHeadAblator(model, tokenizer, device)

    print(f"[{model_name}] zero-ablation sweeps: arithmetic (N={len(arith_q)}), sequence (N={len(seq_q)})")
    base_arith, eff_arith = ablator.compute_all_head_effects(arith_q, arith_a, "head_ablation")
    base_seq, eff_seq = ablator.compute_all_head_effects(seq_q, seq_a, "head_ablation")
    arith_arrays = per_head_delta_arrays(base_arith, eff_arith)
    seq_arrays = per_head_delta_arrays(base_seq, eff_seq)

    # ---- sanity: full-N per-head effects reproduce the saved files ----------
    saved_arith = rq2["per_head_delta_control"]
    saved_seq = robust["c2_sequence_control"]["per_head_delta_sequence_control_zero"]
    max_dev = max(
        max(abs(float(arith_arrays[h].mean()) - saved_arith[head_key(h)]) for h in all_heads),
        max(abs(float(seq_arrays[h].mean()) - saved_seq[head_key(h)]) for h in all_heads),
    )
    print(f"  sanity: max |recomputed - saved| full-N per-head delta = {max_dev:.2e}")
    if max_dev > SANITY_TOL:
        raise SystemExit(f"sanity check failed: {max_dev} > {SANITY_TOL}")

    # ---- copying term: saved held-out effects (N = 100), unchanged ---------
    candidates = [tuple(h) for h in rq2["candidate_heads"]]
    delta_held = {h: rq2["per_head_delta_heldout"][head_key(h)] for h in all_heads}
    copy_lp = primary["baselines"]["induction_full"]["logprob_per_example"]
    n_copy = len(copy_lp)
    copy_held_baseline = float(np.mean(copy_lp[n_copy // 2:]))
    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)

    tasks = {"arithmetic": (arith_arrays, base_arith), "sequence": (seq_arrays, base_seq)}
    out_tasks = {}
    for name, (arrays, base) in tasks.items():
        n_task = len(base)
        full_delta, full_base = subsample(arrays, base, np.arange(n_task), all_heads)
        full = contrast(delta_held, full_delta, candidates, random_draws)
        full.update({"n_control": n_task, "control_baseline_logprob": full_base})

        runs = []
        for s in range(N_SUBSAMPLES):
            seed = SUBSAMPLE_SEED_BASE + s
            idx = np.random.default_rng(seed).choice(n_task, N_EQUAL, replace=False)
            d, b = subsample(arrays, base, idx, all_heads)
            r = contrast(delta_held, d, candidates, random_draws)
            r.update({"seed": seed, "control_baseline_logprob": b})
            runs.append(r)
        specs = np.array([r["candidate_specificity"] for r in runs])
        ps = np.array([r["empirical_p_candidate_beats_random"] for r in runs])
        out_tasks[name] = {
            "full_n": full,
            "primary_subsample": runs[0],
            "sensitivity": {
                "n_subsamples": N_SUBSAMPLES,
                "seeds": [SUBSAMPLE_SEED_BASE, SUBSAMPLE_SEED_BASE + N_SUBSAMPLES - 1],
                "specificity": {"median": float(np.median(specs)), "min": float(specs.min()), "max": float(specs.max())},
                "p": {"median": float(np.median(ps)), "min": float(ps.min()), "max": float(ps.max())},
                "n_p_le_0.05": int(np.sum(ps <= 0.05)),
            },
            "subsamples": runs,
        }
        pr = runs[0]
        print(f"  {name}: full N={n_task} S={full['candidate_specificity']:.3f} p={full['empirical_p_candidate_beats_random']:.3f} | "
              f"N=100 primary S={pr['candidate_specificity']:.3f} p={pr['empirical_p_candidate_beats_random']:.3f} | "
              f"100 subsamples: median p={np.median(ps):.3f}, p<=0.05 in {int(np.sum(ps <= 0.05))}/100")

    results = {
        "config": {
            "model_name": model_name,
            "device": device,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "git_commit": git_commit(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "design": "NAACL/rebuttal/prespec_response_period.md (R1), pre-specified",
            "ablation": "zero (pre-projection)",
            "n_equal": N_EQUAL,
            "subsample_seed_base": SUBSAMPLE_SEED_BASE,
            "n_subsamples": N_SUBSAMPLES,
            "control_sampling_seed": CONTROL_SAMPLING_SEED,
            "n_control_draws": N_CONTROL_DRAWS,
            "sanity_max_abs_dev_vs_saved": max_dev,
            "wall_clock_seconds": None,
        },
        "candidates": [list(h) for h in candidates],
        "copying_term": {"n": n_copy - n_copy // 2, "split": "saved held-out half (examples 100-199)",
                         "baseline_logprob": copy_held_baseline},
        "tasks": out_tasks,
    }
    results["config"]["wall_clock_seconds"] = round(time.time() - t0, 2)
    with open(output_path, "x") as f:  # "x": never overwrite
        json.dump(results, f, indent=2)
    print(f"Saved {output_path} ({results['config']['wall_clock_seconds']} s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", choices=["gpt2", "distilgpt2"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    out = Path(args.output) if args.output else RESULTS_DIR / f"{args.model}_equal_n_specificity.json"
    run(args.model, out)
