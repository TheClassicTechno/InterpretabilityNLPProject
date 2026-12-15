#!/usr/bin/env python3
"""
Exact decomposition of what the naive post-projection hook removes.
Design: revision/prespec/J5_naive_hook_decomposition.md (pre-specified).

For layer l and head index h, the naive hook zeroes channels S_h of the
attention block output o = sum_j W_O^j z^j + b. We split the removed vector
r = [o]_{S_h} into one term per head j plus the bias and report how much of
it is head h's own term. One forward pass; no ablation runs.
Writes revision/experiment_results/<model>_naive_hook_decomposition.json ("x").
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

from scripts.run_neurips_experiments import INDUCTION_SEED, git_commit  # noqa: E402
from src.ablation import attention_modules  # noqa: E402
from src.dataset import get_induction_tasks  # noqa: E402
from src.metrics import _build_batch  # noqa: E402
from src.model_loader import ModelLoader  # noqa: E402

TOL = 1e-4
NORM_EPS = 1e-6
OUT_DIR = ROOT / "revision" / "experiment_results"


def per_head_blocks(out_proj, H):
    """List of H matrices B_j [d_h, d_out] with o = sum_j z_j B_j + b, and the bias (or zeros)."""
    W = out_proj.weight.detach().double()
    if type(out_proj).__name__ == "Conv1D":          # GPT-2: o = x W + b, W [in, out]
        Win = W
    elif isinstance(out_proj, torch.nn.Linear):       # Llama/Qwen: o = x W^T (+ b), W [out, in]
        Win = W.T
    else:
        raise ValueError(f"unsupported projection {type(out_proj).__name__}")
    d_in = Win.shape[0]
    dh = d_in // H
    blocks = [Win[j * dh:(j + 1) * dh, :] for j in range(H)]
    b = out_proj.bias
    bias = b.detach().double() if b is not None else torch.zeros(Win.shape[1], dtype=torch.float64)
    return blocks, bias, dh


def summarize(v):
    v = np.asarray(v, dtype=float)
    return {"median": float(np.median(v)), "mean": float(v.mean()), "min": float(v.min()),
            "max": float(v.max()), "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}


@torch.no_grad()
def run(model_name, out_path):
    t0 = time.time()
    loader = ModelLoader(model_name, device="cpu")
    loader.load()
    model, tok = loader.get_model(), loader.get_tokenizer()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads

    q, a = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    ids, mask, spans = _build_batch(tok, q, a, "cpu")
    scored = torch.zeros_like(mask, dtype=torch.bool)
    for i, (start, _) in enumerate(spans):
        scored[i, start - 1] = True   # logits at the last prompt token score the answer
    allpos = mask.bool()

    captured = {}
    handles = []
    for l in range(L):
        _, out_proj = attention_modules(model, l)

        def hook(m, inp, out, l=l):
            captured[l] = (inp[0].detach().double(), out.detach().double())
        handles.append(out_proj.register_forward_hook(hook))
    try:
        model(input_ids=ids, attention_mask=mask)
    finally:
        for h_ in handles:
            h_.remove()

    per_lh = {}
    max_recon, max_sum_dev, max_alg = 0.0, 0.0, 0.0
    block_ratio_all, self_scored_all, self_all_all = [], [], []
    for l in range(L):
        _, out_proj = attention_modules(model, l)
        blocks, bias, dh = per_head_blocks(out_proj, H)
        x, out = captured[l]
        terms = torch.stack([x[..., j * dh:(j + 1) * dh] @ blocks[j] for j in range(H)])  # [H,B,T,d]
        recon = terms.sum(0) + bias
        full = x @ torch.cat(blocks, 0) + bias
        max_alg = max(max_alg, float((recon - full)[allpos].abs().max()))
        max_recon = max(max_recon, float((recon - out)[allpos].abs().max() / out[allpos].abs().max()))
        width = out.shape[-1] // H          # channel width the naive hook zeroes
        Wfull = torch.cat(blocks, 0)        # [d_in, d_out]
        for h in range(H):
            S = slice(h * width, (h + 1) * width)
            r = recon[..., S]                       # [B,T,w]
            c = terms[..., S]                       # [H,B,T,w]
            cb = bias[S]
            rr = (r * r).sum(-1)                    # [B,T]
            dots = (c * r.unsqueeze(0)).sum(-1)     # [H,B,T]
            bdot = (cb * r).sum(-1)
            sq = (c * c).sum(-1)                    # [H,B,T]
            ok_all = allpos & (rr > NORM_EPS)
            ok_sc = scored & (rr > NORM_EPS)
            share = dots / rr.clamp_min(NORM_EPS)
            bshare = bdot / rr.clamp_min(NORM_EPS)
            sums = share.sum(0) + bshare
            max_sum_dev = max(max_sum_dev, float((sums - 1)[ok_all].abs().max()))
            sqshare = sq[h] / (sq.sum(0) + (cb * cb).sum())

            def m(t, sel):
                return float(t[sel].mean())
            rows_h = Wfull[h * dh:(h + 1) * dh, S]
            block_ratio = float((rows_h ** 2).sum() / (Wfull[:, S] ** 2).sum())
            rec = {
                "self_signed_share_scored": m(share[h], ok_sc),
                "self_signed_share_all": m(share[h], ok_all),
                "bias_signed_share_scored": m(bshare, ok_sc),
                "bias_signed_share_all": m(bshare, ok_all),
                "other_heads_signed_share_scored": m(share.sum(0) - share[h], ok_sc),
                "other_heads_signed_share_all": m(share.sum(0) - share[h], ok_all),
                "self_sqnorm_share_scored": m(sqshare, ok_sc),
                "self_sqnorm_share_all": m(sqshare, ok_all),
                "weight_block_ratio": block_ratio,
                "n_positions_scored": int(ok_sc.sum()), "n_positions_all": int(ok_all.sum()),
            }
            per_lh[f"{l}_{h}"] = rec
            block_ratio_all.append(block_ratio)
            self_scored_all.append(rec["self_signed_share_scored"])
            self_all_all.append(rec["self_signed_share_all"])
    print(f"[{model_name}] sanity: algebra {max_alg:.1e}, relative recon vs fp32 output {max_recon:.1e}, "
          f"share-sum {max_sum_dev:.1e}")
    if max_alg > 1e-9 or max_recon > 1e-5 or max_sum_dev > TOL:
        raise SystemExit("sanity check failed")

    keys = ["self_signed_share_scored", "self_signed_share_all", "bias_signed_share_scored",
            "bias_signed_share_all", "other_heads_signed_share_scored", "other_heads_signed_share_all",
            "self_sqnorm_share_scored", "self_sqnorm_share_all", "weight_block_ratio"]
    summary = {k: summarize([v[k] for v in per_lh.values()]) for k in keys}
    summary["one_over_H"] = 1.0 / H
    summary["P1_median_self_share_scored_below_0.25"] = summary["self_signed_share_scored"]["median"] < 0.25
    summary["P2_block_ratio_median_within_2x_of_1_over_H"] = (
        0.5 / H <= summary["weight_block_ratio"]["median"] <= 2.0 / H)
    per_layer = {str(l): {k: float(np.mean([per_lh[f"{l}_{h}"][k] for h in range(H)]))
                          for k in ["self_signed_share_scored", "bias_signed_share_scored", "weight_block_ratio"]}
                 for l in range(L)}
    for k in ["self_signed_share_scored", "bias_signed_share_scored", "self_sqnorm_share_scored", "weight_block_ratio"]:
        print(f"  {k}: {summary[k]}")

    out = {
        "config": {"model_name": model_name, "device": "cpu", "torch_version": torch.__version__,
                   "transformers_version": transformers.__version__, "git_commit": git_commit(),
                   "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "design": "revision/prespec/J5_naive_hook_decomposition.md (pre-specified)",
                   "num_layers": L, "num_heads": H, "n_examples": len(q), "induction_seed": INDUCTION_SEED,
                   "sanity_max_abs_algebra_error_fp64": max_alg, "sanity_max_relative_recon_error_vs_fp32_output": max_recon,
                   "arithmetic": "float64 (amendment 1)", "sanity_max_abs_share_sum_dev": max_sum_dev,
                   "wall_clock_seconds": None},
        "summary": summary, "per_layer_mean": per_layer, "per_layer_head": per_lh,
    }
    out["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    name = args.model.split("/")[-1].lower()
    run(args.model, Path(args.output) if args.output else OUT_DIR / f"{name}_naive_hook_decomposition.json")
