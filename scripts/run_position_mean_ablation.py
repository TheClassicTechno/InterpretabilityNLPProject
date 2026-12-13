#!/usr/bin/env python3
"""
Role-conditioned (per-length, per-position) mean ablation on GPT-2 copying.
Design: revision/prespec/J3_position_mean_ablation.md (pre-specified,
amendment 1 before any run). A different intervention from mean ablation.
Writes revision/experiment_results/gpt2_position_mean_ablation.json (mode "x").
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
    sample_random_head_sets, spearman_rank_correlation,
)
from src.dataset import get_induction_tasks  # noqa: E402
from src.model_loader import ModelLoader  # noqa: E402
from src.position_mean import grouped_position_mean_effects, length_groups  # noqa: E402

MIN_REF = 10
SANITY_TOL = 1e-4
SAVED = ROOT / "neurips" / "experiment_results"
OUT_DIR = ROOT / "revision" / "experiment_results"


def hk(h):
    return f"{h[0]}_{h[1]}"


def controls(d_held, cands, random_draws, H):
    cand = mean_effect_for_head_set(d_held, cands)
    rand = [mean_effect_for_head_set(d_held, d) for d in random_draws]
    lay_draws = sample_layer_matched_head_sets(cands, H, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED + 1)
    lay = [mean_effect_for_head_set(d_held, d) for d in lay_draws]
    return {"heldout_delta": cand,
            "random_mean": float(np.mean(rand)), "random_p95": float(np.percentile(rand, 95)),
            "p_random": empirical_percentile(cand, rand),
            "layer_matched_mean": float(np.mean(lay)), "layer_matched_p95": float(np.percentile(lay, 95)),
            "p_layer_matched": empirical_percentile(cand, lay)}


def pearson(a, b, keys):
    x = np.array([a[k] for k in keys]); y = np.array([b[k] for k in keys])
    return float(np.corrcoef(x, y)[0, 1])


def run(out_path):
    t0 = time.time()
    zero_saved = json.load(open(SAVED / "gpt2_results.json"))["rq2_candidate_vs_controls"]
    mean_saved = json.load(open(SAVED / "gpt2_meanablation_results.json"))["mean_ablation"]["rq2_candidate_vs_controls"]
    res_saved = json.load(open(SAVED / "gpt2_resample_copying.json"))["primary"]
    loader = ModelLoader("gpt2", device="cpu")
    loader.load()
    model, tok = loader.get_model(), loader.get_tokenizer()
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    L_, H = model.config.num_hidden_layers, model.config.num_attention_heads
    all_heads = [(l, h) for l in range(L_) for h in range(H)]

    q, a = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    disc, held = list(range(100)), list(range(100, 200))
    groups = length_groups(tok, q, a)
    group_counts = {str(k): {"discovery": sum(i < 100 for i in v), "heldout": sum(i >= 100 for i in v)}
                    for k, v in sorted(groups.items())}
    print("length groups:", group_counts)

    # ---- zero ablation: sanity vs saved, and recomputed on the kept subsets
    ablator = ValidatedHeadAblator(model, tok, "cpu")
    zb, ze = ablator.compute_all_head_effects(q, a, "head_ablation")
    zarr = per_head_delta_arrays(zb, ze)
    dev = max(abs(float(zarr[h][100:].mean()) - zero_saved["per_head_delta_heldout"][hk(h)]) for h in all_heads)
    print(f"sanity max |recomputed - saved| zero held-out delta = {dev:.2e}")
    if dev > SANITY_TOL:
        raise SystemExit(f"sanity check failed: {dev}")

    # ---- role-conditioned mean: discovery (means from discovery) ----------
    kd, bd, ed = grouped_position_mean_effects(model, tok, q, a, disc, disc, MIN_REF)
    kh, bh, eh = grouped_position_mean_effects(model, tok, q, a, disc, held, MIN_REF)
    d_disc = {h: float(np.mean(np.array(bd) - np.array(ed[h]))) for h in all_heads}
    held_arr = {h: np.array(bh) - np.array(eh[h]) for h in all_heads}
    d_held = {h: float(held_arr[h].mean()) for h in all_heads}
    print(f"kept discovery {len(kd)}, kept held-out {len(kh)}")

    zero_held_kept = {h: float(zarr[h][kh].mean()) for h in all_heads}
    zero_disc_kept = {h: float(zarr[h][kd].mean()) for h in all_heads}
    zero_sel_kept = sorted(all_heads, key=lambda h: zero_disc_kept[h], reverse=True)[:TOP_K]

    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
    zero_sel = [tuple(h) for h in zero_saved["candidate_heads"]]
    mean_sel = [tuple(h) for h in mean_saved["candidate_heads"]]
    res_sel = [tuple(h) for h in res_saved["r2_resample_selected"]["heads"]]

    # (1) zero-selected heads under role-conditioned mean
    r1 = controls(d_held, zero_sel, random_draws, H)
    per_ex = np.mean([held_arr[h] for h in zero_sel], axis=0)
    _, lo, hi = bootstrap_mean_ci(per_ex, n_boot=2000, seed=0)
    r1["ci95"] = [lo, hi]
    r1["zero_ablation_value_same_examples"] = mean_effect_for_head_set(zero_held_kept, zero_sel)
    r1["zero_ablation_value_saved_full_n"] = zero_saved["candidate_heldout_delta_mean"]
    print(f"(1) zero-selected under pos-mean: {r1['heldout_delta']:.3f} CI [{lo:.3f},{hi:.3f}] "
          f"p_rand={r1['p_random']:.3f} p_layer={r1['p_layer_matched']:.3f} (zero, same ex: "
          f"{r1['zero_ablation_value_same_examples']:.3f})")

    # (2) selection under role-conditioned mean
    sel = sorted(all_heads, key=lambda h: d_disc[h], reverse=True)[:TOP_K]
    r2 = controls(d_held, sel, random_draws, H)
    per_ex2 = np.mean([held_arr[h] for h in sel], axis=0)
    _, lo2, hi2 = bootstrap_mean_ci(per_ex2, n_boot=2000, seed=0)
    r2.update({"heads": [list(h) for h in sel], "ci95": [lo2, hi2],
               "rank_stability_spearman": spearman_rank_correlation(d_disc, d_held)})
    print(f"(2) pos-mean selected {sel}: {r2['heldout_delta']:.3f} p_rand={r2['p_random']:.3f} "
          f"p_layer={r2['p_layer_matched']:.3f}")

    # (3) agreement with other replacement values
    keys = [hk(h) for h in all_heads]
    pm = {hk(h): d_held[h] for h in all_heads}
    zero_keyed = {hk(h): zero_held_kept[h] for h in all_heads}
    agree = {
        "overlap_top5": {"zero_selected_saved": len(set(sel) & set(zero_sel)),
                         "zero_selected_on_kept_discovery": len(set(sel) & set(zero_sel_kept)),
                         "mean_selected": len(set(sel) & set(mean_sel)),
                         "resample_selected": len(set(sel) & set(res_sel))},
        "zero_selected_on_kept_discovery": [list(h) for h in zero_sel_kept],
        "per_head_heldout_correlation": {
            "zero_same_examples": {"pearson": pearson(pm, zero_keyed, keys),
                                   "spearman": spearman_rank_correlation(d_held, zero_held_kept)},
            "mean_saved_full_heldout": {"pearson": pearson(pm, mean_saved["per_head_delta_heldout"], keys),
                                        "spearman": spearman_rank_correlation(
                                            d_held, {h: mean_saved["per_head_delta_heldout"][hk(h)] for h in all_heads})},
            "resample_saved_heldout": {"pearson": pearson(pm, res_saved["per_head_delta_heldout"], keys),
                                       "spearman": spearman_rank_correlation(
                                           d_held, {h: res_saved["per_head_delta_heldout"][hk(h)] for h in all_heads})},
        },
        "note": "mean/resample correlations use their saved held-out sets (100 examples; resample excludes none), "
                "position-mean uses the kept held-out examples; zero is recomputed on the same kept examples",
    }
    print("(3)", json.dumps(agree["overlap_top5"]), json.dumps(agree["per_head_heldout_correlation"]))

    out = {
        "config": {"model_name": "gpt2", "device": "cpu", "torch_version": torch.__version__,
                   "transformers_version": transformers.__version__, "git_commit": git_commit(),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "design": "revision/prespec/J3_position_mean_ablation.md (pre-specified; amendment 1)",
                   "intervention": "per token-length group, per position mean of the head's c_proj-input slice "
                                   "over discovery examples of that group; a different intervention from mean ablation",
                   "min_reference_examples_per_group": MIN_REF, "length_groups": group_counts,
                   "n_discovery_kept": len(kd), "n_heldout_kept": len(kh),
                   "seeds": {"induction": INDUCTION_SEED, "control_sampling": CONTROL_SAMPLING_SEED,
                             "layer_matched": CONTROL_SAMPLING_SEED + 1, "bootstrap": 0},
                   "top_k": TOP_K, "n_control_draws": N_CONTROL_DRAWS,
                   "sanity_max_abs_dev_vs_saved": dev, "wall_clock_seconds": None},
        "r1_zero_selected_under_position_mean": dict(r1, heads=[list(h) for h in zero_sel]),
        "r2_position_mean_selected": r2,
        "r3_agreement": agree,
        "per_head_delta_discovery": jsonable_head_dict(d_disc),
        "per_head_delta_heldout": jsonable_head_dict(d_held),
    }
    out["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} ({out['config']['wall_clock_seconds']} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    run(Path(args.output) if args.output else OUT_DIR / "gpt2_position_mean_ablation.json")
