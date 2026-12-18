#!/usr/bin/env python3
"""
J6: how well does each head-ablation method recover the known IOI circuit in GPT-2 small?
Design: revision/prespec/J6_ioi_circuit_recovery.md (pre-specified, 2026-12-17).

Reruns the saved IOI pipeline (scripts/run_ioi_ablation_methods.py: same prompts, split,
resample sources, mean reference) for zero / mean / resample at the pre-projection location
and adds the naive post-projection hook. Stops unless zero / mean / resample reproduce the
saved per-head effects within 1e-4. Scores each method by the AUC of |mean effect| for the
Wang et al. (2023) circuit heads against all other heads, overall and within layers.
Writes revision/experiment_results/gpt2_ioi_circuit_recovery.json (mode "x").
"""

import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ioi_ablation_methods import (  # noqa: E402
    DATA_SEED, RESAMPLE_SEED, SPLIT_SEED, build_batch, git_commit, layer_means, logit_diff,
    per_head_deltas, resample_sources,
)
from src.ablation import _naive_post_projection_hook, attention_modules  # noqa: E402
from src.dataset import get_ioi_tasks  # noqa: E402

SAVED = ROOT / "results" / "naacl_ioi" / "gpt2_ioi_ablation_methods.json"
OUT = ROOT / "revision" / "experiment_results" / "gpt2_ioi_circuit_recovery.json"
TOL = 1e-4
N_BOOT = 2000
BOOT_SEED = 11
METHODS = ("naive", "zero", "mean", "resample")

# Figure 2 of arXiv 2211.00593 (checked 2026-12-17). "paren": shown in parentheses there.
CIRCUIT = {
    "name_mover": [(9, 9), (9, 6), (10, 0)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (6, 9)],
    "induction_paren": [(5, 8), (5, 9)],
    "duplicate_token": [(0, 1), (3, 0)],
    "duplicate_token_paren": [(0, 10)],
    "previous_token": [(2, 2), (4, 11)],
    "backup_name_mover": [(9, 0), (9, 7), (10, 1), (10, 2), (10, 6), (10, 10), (11, 2), (11, 9)],
}
SETS = {
    "primary_26": sorted({h for v in CIRCUIT.values() for h in v}),
    "sensA_23": sorted({h for k, v in CIRCUIT.items() if not k.endswith("_paren") for h in v}),
    "sensB_core9": sorted(set(CIRCUIT["name_mover"] + CIRCUIT["negative_name_mover"]
                              + CIRCUIT["s_inhibition"])),
}


def auc(scores, positives):
    """P(score of a random positive > score of a random negative); ties count 1/2."""
    pos = np.array([s for h, s in scores.items() if h in positives])
    neg = np.array([s for h, s in scores.items() if h not in positives])
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("need positives and negatives")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def stratified_auc(scores, positives):
    """Same probability over pairs within one layer only; every pair weighted equally."""
    wins, n = 0.0, 0
    for layer in sorted({h[0] for h in scores}):
        pos = [s for h, s in scores.items() if h[0] == layer and h in positives]
        neg = [s for h, s in scores.items() if h[0] == layer and h not in positives]
        for p in pos:
            for q in neg:
                wins += 1.0 if p > q else (0.5 if p == q else 0.0)
                n += 1
    if n == 0:
        raise ValueError("no within-layer pairs")
    return wins / n


def precision_at(scores, positives, k):
    top = sorted(scores, key=lambda h: scores[h], reverse=True)[:k]
    return sum(h in positives for h in top) / k


def naive_deltas(model, batch, io, s):
    input_ids, mask, last = batch
    base = logit_diff(model, input_ids, mask, last, io, s)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    out = {}
    for layer in range(L):
        attn, _ = attention_modules(model, layer)
        for head in range(H):
            hd = attn.register_forward_hook(_naive_post_projection_hook(head, H))
            try:
                abl = logit_diff(model, input_ids, mask, last, io, s)
            finally:
                hd.remove()
            out[(layer, head)] = base - abl
    return base, out


def metrics_for(per_prompt, heads):
    """per_prompt: {head: array over prompts}. Returns metrics from |mean effect|."""
    sc = {h: abs(float(np.mean(per_prompt[h]))) for h in heads}
    res = {}
    for name, pos in SETS.items():
        P = set(pos)
        res[name] = {"auc": auc(sc, P), "auc_within_layer": stratified_auc(sc, P),
                     "precision_at_k": precision_at(sc, P, len(P)), "k": len(P),
                     "circuit_in_top5": int(precision_at(sc, P, 5) * 5 + 0.5),
                     "circuit_in_top10": int(precision_at(sc, P, 10) * 10 + 0.5)}
    return res


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    t0 = time.time()
    saved = json.loads(SAVED.read_text())
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2", torch_dtype=torch.float32).to("cpu").eval()
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    heads = [(l, h) for l in range(L) for h in range(H)]

    # Same construction as run_ioi_ablation_methods.main (same seeds, same call order).
    exs = get_ioi_tasks(tok, n=200, seed=DATA_SEED)
    idx = list(range(len(exs)))
    random.Random(SPLIT_SEED).shuffle(idx)
    half = len(idx) // 2
    splits = {"discovery": [exs[i] for i in idx[:half]], "heldout": [exs[i] for i in idx[half:]]}
    rng = random.Random(RESAMPLE_SEED)
    per_split = {}
    for name, se in splits.items():
        batch = build_batch(tok, [e["prompt"] for e in se], "cpu")
        io = torch.tensor([tok.encode(e["io"])[0] for e in se])
        s = torch.tensor([tok.encode(e["s"])[0] for e in se])
        src, _ = resample_sources(model, tok, se, "cpu", rng)
        per_split[name] = {"batch": batch, "io": io, "s": s, "src": src}
    disc_means = layer_means(model, per_split["discovery"]["batch"])

    deltas, checks = {}, {}
    for m in METHODS:
        parts = []
        for name in ("discovery", "heldout"):
            d = per_split[name]
            if m == "naive":
                base, dl = naive_deltas(model, d["batch"], d["io"], d["s"])
            else:
                base, dl = per_head_deltas(model, d["batch"], d["io"], d["s"], m,
                                           means=disc_means, source=d["src"])
            dev = abs(float(base.mean()) - saved["baseline"][name]["mean_logit_diff"])
            checks[f"baseline_{name}_absdev"] = max(dev, checks.get(f"baseline_{name}_absdev", 0.0))
            if dev > TOL:
                raise SystemExit(f"SANITY FAIL baseline {name}: dev {dev}")
            parts.append(dl)
        deltas[m] = {h: np.concatenate([parts[0][h], parts[1][h]]) for h in heads}
        if m != "naive":
            sv = saved["per_head_mean_effect"][m]
            dev = max(abs(float(np.mean(deltas[m][h])) - sv[f"{h[0]}.{h[1]}"]) for h in heads)
            checks[f"{m}_per_head_max_absdev"] = dev
            if dev > TOL:
                raise SystemExit(f"SANITY FAIL {m}: max per-head dev {dev}")
        print(f"done {m} ({time.time() - t0:.0f}s)", flush=True)

    point = {m: metrics_for(deltas[m], heads) for m in METHODS}

    # Bootstrap over prompts (same index draws for every method -> paired differences).
    n = len(next(iter(deltas["zero"].values())))
    rs = np.random.default_rng(BOOT_SEED)
    boot = {m: {s: {"auc": [], "auc_within_layer": []} for s in SETS} for m in METHODS}
    mats = {m: np.stack([deltas[m][h] for h in heads]) for m in METHODS}
    for _ in range(N_BOOT):
        ix = rs.integers(0, n, n)
        for m in METHODS:
            sc = dict(zip(heads, np.abs(mats[m][:, ix].mean(1))))
            for sname, pos in SETS.items():
                P = set(pos)
                boot[m][sname]["auc"].append(auc(sc, P))
                boot[m][sname]["auc_within_layer"].append(stratified_auc(sc, P))

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    for m in METHODS:
        for sname in SETS:
            for key in ("auc", "auc_within_layer"):
                point[m][sname][f"{key}_ci95"] = ci(boot[m][sname][key])
                if m != "naive":
                    diff = np.array(boot[m][sname][key]) - np.array(boot["naive"][sname][key])
                    point[m][sname][f"{key}_minus_naive"] = (point[m][sname][key]
                                                             - point["naive"][sname][key])
                    point[m][sname][f"{key}_minus_naive_ci95"] = ci(diff)

    prim = "primary_26"
    preds = {
        "P1_each_correct_auc_gt_naive_ci_excludes_0": all(
            point[m][prim]["auc_minus_naive_ci95"][0] > 0 for m in ("zero", "mean", "resample")),
        "P2a_naive_within_layer_ci_includes_0.5": (
            point["naive"][prim]["auc_within_layer_ci95"][0] <= 0.5
            <= point["naive"][prim]["auc_within_layer_ci95"][1]),
        "P2b_correct_within_layer_lower_ci_gt_0.5": all(
            point[m][prim]["auc_within_layer_ci95"][0] > 0.5 for m in ("zero", "mean", "resample")),
        "P3_mean_and_resample_auc_gt_zero": all(
            point[m][prim]["auc"] > point["zero"][prim]["auc"] for m in ("mean", "resample")),
    }

    result = {
        "design": "revision/prespec/J6_ioi_circuit_recovery.md (pre-specified 2026-12-17)",
        "metrics": point,
        "predictions": preds,
        "sanity_checks": checks,
        "circuit_heads": {k: [f"{l}.{h}" for l, h in v] for k, v in CIRCUIT.items()},
        "sets": {k: [f"{l}.{h}" for l, h in v] for k, v in SETS.items()},
        "per_head_mean_effect": {m: {f"{l}.{h}": float(np.mean(deltas[m][(l, h)])) for l, h in heads}
                                 for m in METHODS},
        "config": {
            "model": "gpt2", "device": "cpu", "dtype": "float32", "n_prompts": n,
            "seeds": {"data": DATA_SEED, "split": SPLIT_SEED, "resample": RESAMPLE_SEED,
                      "bootstrap": BOOT_SEED},
            "n_boot": N_BOOT, "score": "|mean effect over all prompts|",
            "reproduces": str(SAVED.relative_to(ROOT)),
            "circuit_source": "Wang et al. 2023 (arXiv 2211.00593), Figure 2",
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "python": sys.version.split()[0], "git_commit": git_commit(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_s": round(time.time() - t0, 1),
        },
    }
    with open(OUT, "x") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {OUT}")
    print(json.dumps({m: {k: point[m][prim][k] for k in point[m][prim]} for m in METHODS}, indent=1))
    print(json.dumps(preds, indent=1))


if __name__ == "__main__":
    main()
