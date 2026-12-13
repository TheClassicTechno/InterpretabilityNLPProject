#!/usr/bin/env python3
"""
Variable-length copying: positional-shortcut test.
Design: revision/prespec/J2_variable_length_copying.md (pre-specified, amended
once before any run). Reported regardless of outcome.

Copying "w1..wL . w1..w(L-1)" -> " wL", L in {3,4,5,6}, so the offset from
the prediction position back to the answer varies (L) instead of always 4.
Zero ablation at the pre-projection location. Writes
revision/experiment_results/<model>_variable_length_copying.json (mode "x").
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_neurips_experiments import (  # noqa: E402
    CONTROL_SAMPLING_SEED, INDUCTION_SEED, N_CONTROL_DRAWS, TOP_K, git_commit, jsonable_head_dict,
    per_head_delta_arrays,
)
from src.ablation import ValidatedHeadAblator  # noqa: E402
from src.controls import (  # noqa: E402
    bootstrap_mean_ci, empirical_percentile, mean_effect_for_head_set, sample_layer_matched_head_sets,
    sample_random_head_sets, spearman_rank_correlation, specificity_statistic,
)
from src.dataset import get_induction_tasks, get_sequence_continuation_tasks  # noqa: E402
from src.metrics import logprob_of_continuation_batch, teacher_forced_exact_match_batch  # noqa: E402
from src.model_loader import ModelLoader  # noqa: E402
from src.revision_tasks import VL_LENGTHS, get_variable_length_copying_tasks, stratified_split  # noqa: E402

N_PER_LENGTH = 50
N_DISC_PER_LENGTH = 25
SEED_BASE = 100
SANITY_TOL = 1e-4
SAVED = ROOT / "neurips" / "experiment_results"
OUT_DIR = ROOT / "revision" / "experiment_results"


def hk(h):
    return f"{h[0]}_{h[1]}"


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def vs_controls(d_held, cands, random_draws, num_heads):
    cand = mean_effect_for_head_set(d_held, cands)
    rand = [mean_effect_for_head_set(d_held, d) for d in random_draws]
    layer_draws = sample_layer_matched_head_sets(cands, num_heads, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED + 1)
    lay = [mean_effect_for_head_set(d_held, d) for d in layer_draws]
    return {
        "candidate_heldout_delta": cand,
        "random_mean": float(np.mean(rand)), "random_p95": float(np.percentile(rand, 95)),
        "p_random": empirical_percentile(cand, rand),
        "layer_matched_mean": float(np.mean(lay)), "layer_matched_p95": float(np.percentile(lay, 95)),
        "p_layer_matched": empirical_percentile(cand, lay),
    }


def run(model_name, out_path):
    t0 = time.time()
    primary = json.load(open(SAVED / f"{model_name}_results.json"))["rq2_candidate_vs_controls"]
    loader = ModelLoader(model_name, device="cpu")
    loader.load()
    model, tok = loader.get_model(), loader.get_tokenizer()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    L_, H = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(L_) for h in range(H)]
    ablator = ValidatedHeadAblator(model, tok, "cpu")

    # ---- sanity: original copying held-out per-head deltas reproduce ------
    cq, ca = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    b0, e0 = ablator.compute_all_head_effects(cq, ca, "head_ablation")
    arr0 = per_head_delta_arrays(b0, e0)
    dev = max(abs(float(arr0[h][100:].mean()) - primary["per_head_delta_heldout"][hk(h)]) for h in all_heads)
    print(f"[{model_name}] sanity max |recomputed - saved| held-out delta = {dev:.2e}")
    if dev > SANITY_TOL:
        raise SystemExit(f"sanity check failed: {dev}")

    # ---- variable-length copying ------------------------------------------
    q, a, lens = get_variable_length_copying_tasks(tok, N_PER_LENGTH, VL_LENGTHS, SEED_BASE)
    disc, held = stratified_split(lens, N_DISC_PER_LENGTH)
    base, eff = ablator.compute_all_head_effects(q, a, "head_ablation")
    arr = per_head_delta_arrays(base, eff)  # head -> (200,)
    d_disc = {h: float(arr[h][disc].mean()) for h in all_heads}
    d_held = {h: float(arr[h][held].mean()) for h in all_heads}
    acc = teacher_forced_exact_match_batch(model, tok, q, a, "cpu")
    lens_arr = np.array(lens)
    baselines = {str(L): {"n": int((lens_arr == L).sum()),
                          "exact_match": float(np.mean([acc[i] for i in range(len(q)) if lens[i] == L])),
                          "logprob_mean": float(np.mean([base[i] for i in range(len(q)) if lens[i] == L]))}
                 for L in VL_LENGTHS}
    baselines["all"] = {"n": len(q), "exact_match": float(np.mean(acc)), "logprob_mean": float(np.mean(base))}
    print(f"  baselines: {baselines}")

    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)

    # ---- A: transfer of the saved primary candidates -----------------------
    prim = [tuple(h) for h in primary["candidate_heads"]]
    A = vs_controls(d_held, prim, random_draws, H)
    A["candidates"] = [list(h) for h in prim]
    per_L = {}
    for L in VL_LENGTHS:
        idx = [i for i in held if lens[i] == L]
        dL = {h: float(arr[h][idx].mean()) for h in all_heads}
        cand = mean_effect_for_head_set(dL, prim)
        rand = [mean_effect_for_head_set(dL, d) for d in random_draws]
        per_ex = np.mean([arr[h][idx] for h in prim], axis=0)
        m, lo, hi = bootstrap_mean_ci(per_ex, n_boot=2000, seed=0)
        per_L[str(L)] = {"n_heldout": len(idx), "candidate_delta": cand, "ci95": [lo, hi],
                         "random_mean": float(np.mean(rand)), "random_p95": float(np.percentile(rand, 95)),
                         "p_random": empirical_percentile(cand, rand),
                         "per_head_delta": {hk(h): float(arr[h][idx].mean()) for h in prim}}
    adj = holm([per_L[str(L)]["p_random"] for L in VL_LENGTHS])
    for L, p in zip(VL_LENGTHS, adj):
        per_L[str(L)]["p_random_holm"] = p
    A["per_length"] = per_L
    print(f"  A: held={A['candidate_heldout_delta']:.3f} p_rand={A['p_random']:.3f} p_layer={A['p_layer_matched']:.3f}")
    for L in VL_LENGTHS:
        r = per_L[str(L)]
        print(f"    L={L}: delta={r['candidate_delta']:.3f} CI=[{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}] "
              f"p={r['p_random']:.3f} holm={r['p_random_holm']:.3f}")

    # ---- B: reselection ----------------------------------------------------
    resel = sorted(all_heads, key=lambda h: d_disc[h], reverse=True)[:TOP_K]
    B = vs_controls(d_held, resel, random_draws, H)
    B.update({"candidates": [list(h) for h in resel],
              "overlap_with_primary": len(set(resel) & set(prim)),
              "rank_stability_spearman": spearman_rank_correlation(d_disc, d_held)})
    print(f"  B: resel={resel} overlap={B['overlap_with_primary']} held={B['candidate_heldout_delta']:.3f} "
          f"p_rand={B['p_random']:.3f} p_layer={B['p_layer_matched']:.3f}")

    # ---- C: specificity of reselected heads vs sequence control (secondary)
    sq, sa, _ = get_sequence_continuation_tasks(tok)
    sb, se = ablator.compute_all_head_effects(sq, sa, "head_ablation")
    sarr = per_head_delta_arrays(sb, se)
    d_seq = {h: float(sarr[h].mean()) for h in all_heads}
    spec = specificity_statistic(d_held, d_seq, resel)
    spec_rand = [specificity_statistic(d_held, d_seq, d) for d in random_draws]
    C = {"candidate_specificity": spec, "random_mean": float(np.mean(spec_rand)),
         "p_random": empirical_percentile(spec, spec_rand),
         "vl_heldout_baseline_logprob": float(np.mean([base[i] for i in held])),
         "sequence_baseline_logprob": float(np.mean(sb)), "n_sequence": len(sq),
         "note": "secondary: the sequence control has a fixed length"}
    print(f"  C: spec={spec:.3f} p={C['p_random']:.3f}")

    res = {
        "config": {"model_name": model_name, "device": "cpu", "torch_version": torch.__version__,
                   "transformers_version": transformers.__version__, "git_commit": git_commit(),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "design": "revision/prespec/J2_variable_length_copying.md (pre-specified; amendment 1)",
                   "seeds": {"vl_seed_base": SEED_BASE, "control_sampling": CONTROL_SAMPLING_SEED,
                             "layer_matched": CONTROL_SAMPLING_SEED + 1, "bootstrap": 0},
                   "lengths": list(VL_LENGTHS), "n_per_length": N_PER_LENGTH,
                   "n_discovery": len(disc), "n_heldout": len(held), "top_k": TOP_K,
                   "n_control_draws": N_CONTROL_DRAWS, "ablation": "zero, pre-projection",
                   "sanity_max_abs_dev_vs_saved": dev, "wall_clock_seconds": None},
        "baselines": baselines,
        "A_primary_transfer": A, "B_reselection": B, "C_sequence_specificity": C,
        "per_head_delta_discovery": jsonable_head_dict(d_disc),
        "per_head_delta_heldout": jsonable_head_dict(d_held),
        "per_head_delta_sequence_control": jsonable_head_dict(d_seq),
    }
    res["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path} ({res['config']['wall_clock_seconds']} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", choices=["gpt2", "distilgpt2"])
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    run(args.model, Path(args.output) if args.output else OUT_DIR / f"{args.model}_variable_length_copying.json")
