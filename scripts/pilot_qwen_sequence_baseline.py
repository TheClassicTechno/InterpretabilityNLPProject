#!/usr/bin/env python3
"""
Task 1 pilot: unablated Qwen2.5-1.5B-Instruct baseline on the Qwen
format-matched sequence-continuation control (no ablation, no head
selection, no specificity statistic).

1. Sanity check: reproduce the saved copying baseline
   (qwen2.5-1.5b-instruct_meanablation_results.json, baselines.induction_full:
   exact match 0.990, mean log-prob -0.381766). Abort if exact match differs or
   |log-prob deviation| > 1e-3; flag (but continue) above 1e-4.
2. Exact match and gold log-prob on get_qwen_sequence_continuation_tasks,
   overall and per ordering, next to the copying baseline.

`--families` restricts the pool to a subset of orderings (used only for
reported pool adjustments). Output is opened with mode "x" and must lie
outside the repository.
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

from scripts.run_neurips_experiments import INDUCTION_SEED, git_commit  # noqa: E402
from src.dataset import get_induction_tasks, get_qwen_sequence_continuation_tasks  # noqa: E402
from src.metrics import logprob_of_continuation_batch, teacher_forced_exact_match_batch  # noqa: E402
from src.model_loader import PINNED_REVISIONS, ModelLoader  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SAVED = REPO / "neurips" / "experiment_results" / "qwen2.5-1.5b-instruct_meanablation_results.json"
SANITY_FLAG_TOL = 1e-4
SANITY_ABORT_TOL = 1e-3
FAR_OFF_ACC_PP = 0.10      # far off: exact match more than 10 pp below copying
FAR_OFF_LOGPROB = 0.5      # far off: log-prob more than 0.5 nats below copying


def outside_repo(path: Path) -> Path:
    path = path.resolve()
    if path == REPO or REPO in path.parents:
        raise SystemExit(f"refusing to write inside the repository: {path}")
    return path


def summarize(acc, lp, families):
    counts = Counter(families)
    return {
        "n": len(acc),
        "accuracy_mean": float(np.mean(acc)),
        "logprob_mean": float(np.mean(lp)),
        "by_family": {
            f: {"n": counts[f],
                "accuracy_mean": float(np.mean([a for a, ff in zip(acc, families) if ff == f])),
                "logprob_mean": float(np.mean([v for v, ff in zip(lp, families) if ff == f]))}
            for f in counts
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="JSON path outside the repo (mode 'x')")
    parser.add_argument("--families", nargs="+", default=None, help="restrict the pool (adjustment attempts)")
    parser.add_argument("--attempt-label", default="attempt_0_full_pool")
    args = parser.parse_args()
    out_path = outside_repo(Path(args.output))
    t0 = time.time()

    revision = PINNED_REVISIONS[MODEL]
    loader = ModelLoader(MODEL, device="cpu", revision=revision)
    loader.load()
    model, tok, device = loader.get_model(), loader.get_tokenizer(), loader.get_device()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    # ---- 1. sanity: saved copying baseline ---------------------------------
    saved = json.load(open(SAVED))["baselines"]["induction_full"]
    copy_q, copy_a = get_induction_tasks(tok, n=200, seed=INDUCTION_SEED)
    copy_acc = teacher_forced_exact_match_batch(model, tok, copy_q, copy_a, device)
    copy_lp = logprob_of_continuation_batch(model, tok, copy_q, copy_a, device)
    acc_dev = abs(float(np.mean(copy_acc)) - saved["accuracy_mean"])
    lp_dev = abs(float(np.mean(copy_lp)) - saved["logprob_mean"])
    print(f"sanity: copying acc={np.mean(copy_acc):.4f} (saved {saved['accuracy_mean']:.4f}) "
          f"logprob={np.mean(copy_lp):.6f} (saved {saved['logprob_mean']:.6f}) |dev|={lp_dev:.2e}")
    if acc_dev > 0 or lp_dev > SANITY_ABORT_TOL:
        raise SystemExit(f"sanity check failed: acc dev {acc_dev}, log-prob dev {lp_dev}")
    sanity_flag = lp_dev > SANITY_FLAG_TOL
    if sanity_flag:
        print(f"WARNING: log-prob deviation {lp_dev:.2e} exceeds {SANITY_FLAG_TOL} (below abort tolerance)")
    t_sanity = time.time() - t0

    # ---- 2. sequence-control baseline ---------------------------------------
    seq_q, seq_a, seq_f = get_qwen_sequence_continuation_tasks(tok, seed=0)
    if args.families:
        keep = [i for i, f in enumerate(seq_f) if f in set(args.families)]
        seq_q, seq_a, seq_f = ([x[i] for i in keep] for x in (seq_q, seq_a, seq_f))
    t1 = time.time()
    seq_acc = teacher_forced_exact_match_batch(model, tok, seq_q, seq_a, device)
    seq_lp = logprob_of_continuation_batch(model, tok, seq_q, seq_a, device)
    t_seq = time.time() - t1
    seq = summarize(seq_acc, seq_lp, seq_f)
    copy = {"n": len(copy_q), "accuracy_mean": float(np.mean(copy_acc)), "logprob_mean": float(np.mean(copy_lp))}
    far_off = (seq["accuracy_mean"] < copy["accuracy_mean"] - FAR_OFF_ACC_PP
               or seq["logprob_mean"] < copy["logprob_mean"] - FAR_OFF_LOGPROB)
    print(f"sequence control ({args.attempt_label}): n={seq['n']} acc={seq['accuracy_mean']:.3f} "
          f"logprob={seq['logprob_mean']:.3f} | copying acc={copy['accuracy_mean']:.3f} "
          f"logprob={copy['logprob_mean']:.3f} | far off: {far_off}")
    for f, s in seq["by_family"].items():
        print(f"  {f:26s} n={s['n']:3d} acc={s['accuracy_mean']:.3f} logprob={s['logprob_mean']:.3f}")

    result = {
        "config": {
            "model_name": MODEL, "revision": revision, "device": device, "dtype": str(model.dtype),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": {"induction": INDUCTION_SEED, "sequence_order": 0},
            "attempt_label": args.attempt_label, "families_filter": args.families,
            "far_off_rule": f"accuracy < copying - {FAR_OFF_ACC_PP} or log-prob < copying - {FAR_OFF_LOGPROB}",
            "ablation": "none",
            "seconds_load_and_sanity": round(t_sanity, 1),
            "seconds_sequence_baseline_two_forward_passes": round(t_seq, 1),
            "wall_clock_seconds": None,
        },
        "sanity": {"copying_accuracy": copy["accuracy_mean"], "saved_accuracy": saved["accuracy_mean"],
                   "copying_logprob": copy["logprob_mean"], "saved_logprob": saved["logprob_mean"],
                   "abs_dev_logprob": lp_dev, "flagged_above_1e-4": sanity_flag},
        "copying_baseline": copy,
        "sequence_control_baseline": seq,
        "far_off": far_off,
        "per_example": [{"question": q, "answer": a, "family": f, "exact_match": bool(m), "logprob": v}
                        for q, a, f, m, v in zip(seq_q, seq_a, seq_f, seq_acc, seq_lp)],
    }
    result["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    with open(out_path, "x") as fh:  # never overwrite
        json.dump(result, fh, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
