#!/usr/bin/env python3
"""
Task 1: format-matched sequence-continuation control for Qwen2.5-1.5B-Instruct
(pre-spec: design/prespec_task1_qwen_control.md, with Amendment 1 of
2026-12-19; modeled on C2 of scripts/run_camera_ready_robustness.py).
NOT RUN as of writing.

The GPT-2 control ("1 2 3 4 . 5 6 7" -> " 8") keeps only 37 examples under
Qwen's tokenizer, which splits " 8" into " " + "8". This script uses
get_qwen_sequence_continuation_tasks instead (92 examples, same template).

Order of work:
  1. Sanity checks, before any sweep (abort above SANITY_TOL = 1e-4, as in
     the camera-ready scripts):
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
     Amendment 1, item 2: each is also tested against 1,000 layer-matched
     5-head draws (sample_layer_matched_head_sets, seed 43 =
     CONTROL_SAMPLING_SEED + 1, as in the paper; Amendment 1a).
  5. Amendment 1, item 1: exact match with the 5 zero candidates ablated
     together (zero ablation), on the 200 copying examples (the 99.0%
     baseline the prediction quotes; the held-out 100 are also reported) and
     on the 92 sequence examples. Each drop is unablated minus ablated, in
     percentage points; the sequence drop is "about the same" as copying's if
     they differ by at most 10 points, "less" if it is smaller by more than
     10, "more" if it is larger by more than 10 (exact fractions, no float
     rounding at the boundary).

Writes revision/experiment_results/qwen2.5-1.5b-instruct_sequence_control_task1.json
with mode "x" (refuses to overwrite; Amendment 1, item 3). Refuses any output
under neurips/experiment_results/, whose saved files are only read.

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
from contextlib import contextmanager
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import transformers

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_camera_ready_robustness import SANITY_TOL, contrast_vs_random, head_key  # noqa: E402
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
from src.controls import sample_layer_matched_head_sets, sample_random_head_sets  # noqa: E402
from src.dataset import get_induction_tasks, get_qwen_sequence_continuation_tasks  # noqa: E402
from src.metrics import logprob_of_continuation_batch, teacher_forced_exact_match_batch  # noqa: E402
from src.model_loader import PINNED_REVISIONS, ModelLoader  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RESULTS_DIR = REPO / "neurips" / "experiment_results"  # read-only
SAVED_FILE = RESULTS_DIR / "qwen2.5-1.5b-instruct_meanablation_results.json"
DEFAULT_OUTPUT = REPO / "revision" / "experiment_results" / "qwen2.5-1.5b-instruct_sequence_control_task1.json"
SEQUENCE_SEED = 0
LAYER_MATCHED_SEED = CONTROL_SAMPLING_SEED + 1  # 43: Amendment 1a, the paper's seed (run_neurips_experiments.py:114)
EM_MARGIN_PP = 10        # Amendment 1, item 1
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


@contextmanager
def joint_ablation(ablator, heads, method, means=None):
    """Ablate every head in `heads` at once (one pre-hook per head, the same
    hooks as the single-head sweep); all hooks are removed on exit."""
    handles = []
    try:
        for layer_idx, head_idx in heads:
            handles.append(ablator._register(layer_idx, head_idx, method, means))
        yield
    finally:
        for handle in handles:
            handle.remove()


def joint_ablation_exact_match(ablator, questions, answers, heads, method="head_ablation", means=None):
    """Teacher-forced exact match per example with `heads` ablated together."""
    with joint_ablation(ablator, heads, method, means):
        return teacher_forced_exact_match_batch(ablator.model, ablator.tokenizer, questions, answers, ablator.device)


def exact_match_drop_pp(unablated, ablated):
    """Unablated minus ablated exact match, in percentage points, as an exact Fraction."""
    if len(unablated) != len(ablated) or not unablated:
        raise ValueError(f"need two non-empty lists of equal length, got {len(unablated)} and {len(ablated)}")
    return Fraction(100 * (sum(map(bool, unablated)) - sum(map(bool, ablated))), len(unablated))


def compare_drops(copying_drop_pp, sequence_drop_pp, margin=EM_MARGIN_PP):
    """Amendment 1, item 1: the sequence drop relative to copying's."""
    diff = Fraction(sequence_drop_pp) - Fraction(copying_drop_pp)
    if diff < -margin:
        return "less"
    if diff > margin:
        return "more"
    return "about the same"


def layer_matched_draws(candidates, num_heads_per_layer):
    """Amendment 1, item 2 (seed per Amendment 1a): the paper's layer-matched procedure, seed 43."""
    return sample_layer_matched_head_sets(candidates, num_heads_per_layer, N_CONTROL_DRAWS, seed=LAYER_MATCHED_SEED)


def specificity_blocks(target, control, candidates, random_draws, layer_draws):
    """contrast_vs_random against the random draws (top level, as before) and
    against the layer-matched draws (under "layer_matched")."""
    block = contrast_vs_random(target, control, candidates, random_draws)
    block["n_random_draws"] = len(random_draws)
    block["layer_matched"] = contrast_vs_random(target, control, candidates, layer_draws)
    block["layer_matched"]["n_draws"] = len(layer_draws)
    block["layer_matched"]["seed"] = LAYER_MATCHED_SEED
    return block


def top_k_heads(per_head_delta, k=TOP_K):
    """The paper's selection rule: the k heads with the largest discovery Delta."""
    return sorted(per_head_delta, key=lambda h: per_head_delta[h], reverse=True)[:k]


def parse_head_dict(d):
    return {tuple(int(x) for x in key.split("_")): float(v) for key, v in d.items()}


def check(label, deviation, record):
    record[label] = deviation
    print(f"  sanity {label}: |dev| = {deviation:.2e}")
    if deviation > SANITY_TOL:
        raise SystemExit(f"sanity check failed: {label} deviation {deviation} > {SANITY_TOL}")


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
        "copying_200_joint_zero_exact_match": 1,          # 5: top-5 zero candidates ablated together
        "sequence_92_joint_zero_exact_match": 1,          # 5: same, on the sequence control
    }


def run(output_path: Path, smoke: bool):
    t0 = time.time()
    timings = {}
    if output_path.exists():  # fail before hours of compute; the write below also uses "x"
        raise SystemExit(f"output exists, refusing to overwrite: {output_path}")
    if RESULTS_DIR.resolve() in output_path.resolve().parents:
        raise SystemExit(f"neurips/experiment_results/ is read-only: {output_path}")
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

    # ---- 4. specificity against the same random draws, and layer-matched ---
    random_draws = sample_random_head_sets(all_heads, TOP_K, N_CONTROL_DRAWS, seed=CONTROL_SAMPLING_SEED)
    zero_held = {h: zero_saved["per_head_delta_heldout"][head_key(h)] for h in all_heads}
    mean_held = {h: mean_saved["per_head_delta_heldout"][head_key(h)] for h in all_heads}
    zero_block = specificity_blocks(zero_held, delta_seq_zero, zero_cands, random_draws,
                                    layer_matched_draws(zero_cands, num_heads))
    zero_block.update({"candidates": [list(h) for h in zero_cands], "ablation": "zero (pre-projection)",
                       "arith_reference_specificity_p": zero_saved["specificity"]["empirical_p_candidate_beats_random"]})
    mean_block = specificity_blocks(mean_held, delta_seq_mean, mean_cands, random_draws,
                                    layer_matched_draws(mean_cands, num_heads))
    mean_block.update({"candidates": [list(h) for h in mean_cands],
                       "ablation": "mean (reference means: copying discovery split, all non-padding positions)",
                       "arith_reference_specificity_p": mean_saved["specificity"]["empirical_p_candidate_beats_random"]})
    for label, blk in (("zero", zero_block), ("mean", mean_block)):
        if not smoke:
            lm = blk["layer_matched"]
            print(f"  {label}: spec={blk['candidate_specificity']:.3f} p={blk['empirical_p_candidate_beats_random']:.3f} "
                  f"seq-delta cand={blk['candidate_control_task_delta']:.3f} "
                  f"p(seq-delta, random)={blk['empirical_p_candidate_control_delta_ge_random']:.3f} "
                  f"p(seq-delta, layer-matched)={lm['empirical_p_candidate_control_delta_ge_random']:.3f}")

    # ---- 5. exact match with the top-5 zero candidates ablated together -----
    t = time.time()
    joint_heads = SMOKE_HEADS if smoke else zero_cands
    em_copy_q, em_copy_a, em_copy_base = copy_q, copy_a, copy_acc
    em_seq_base = seq_acc[:len(seq_q)]
    if smoke:
        em_copy_q, em_copy_a, em_copy_base = copy_q[:SMOKE_N_EXAMPLES], copy_a[:SMOKE_N_EXAMPLES], copy_acc[:SMOKE_N_EXAMPLES]
    copy_abl = joint_ablation_exact_match(ablator, em_copy_q, em_copy_a, joint_heads)
    seq_abl = joint_ablation_exact_match(ablator, seq_q, seq_a, joint_heads)
    copy_drop = exact_match_drop_pp(em_copy_base, copy_abl)
    seq_drop = exact_match_drop_pp(em_seq_base, seq_abl)
    em_block = {
        "heads_ablated_together": [list(h) for h in joint_heads],
        "ablation": "zero (pre-projection), all heads at once",
        "copying": {"n": len(em_copy_q), "unablated_exact_match": float(np.mean(em_copy_base)),
                    "ablated_exact_match": float(np.mean(copy_abl)), "drop_pp": float(copy_drop),
                    "drop_pp_exact": str(copy_drop)},
        "sequence_control": {"n": len(seq_q), "unablated_exact_match": float(np.mean(em_seq_base)),
                             "ablated_exact_match": float(np.mean(seq_abl)), "drop_pp": float(seq_drop),
                             "drop_pp_exact": str(seq_drop),
                             "ablated_by_family": {
                                 f: float(np.mean([a for a, ff in zip(seq_abl, seq_f) if ff == f]))
                                 for f in Counter(seq_f)}},
        "sequence_minus_copying_drop_pp": float(seq_drop - copy_drop),
        "margin_pp": EM_MARGIN_PP,
        "sequence_drop_vs_copying": compare_drops(copy_drop, seq_drop),
        "rule": ("Amendment 1, item 1: 'about the same' if the drops differ by at most 10 points; 'less' if the "
                 "sequence drop is smaller by more than 10; 'more' if larger by more than 10. Copying drop on all "
                 "200 copying examples (the 99.0% baseline the prediction quotes)."),
    }
    if not smoke:
        held_base, held_abl = copy_acc[half:], copy_abl[half:]  # the held-out split
        em_block["copying_heldout_only"] = {
            "n": len(held_base), "unablated_exact_match": float(np.mean(held_base)),
            "ablated_exact_match": float(np.mean(held_abl)),
            "drop_pp": float(exact_match_drop_pp(held_base, held_abl)),
            "note": "descriptive only; the classification uses all 200",
        }
        print(f"  joint zero ablation of {joint_heads}: copying drop {float(copy_drop):.1f} pp, "
              f"sequence drop {float(seq_drop):.1f} pp -> sequence drop is {em_block['sequence_drop_vs_copying']}")
    timings["joint_exact_match"] = round(time.time() - t, 1)

    results = {
        "config": {
            "model_name": MODEL, "revision": revision, "device": device, "dtype": str(model.dtype),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "git_commit": git_commit(), "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "design": "design/prespec_task1_qwen_control.md (with Amendments 1 and 1a, 2026-12-19)",
            "smoke": smoke,
            "seeds": {"induction": INDUCTION_SEED, "sequence_order": SEQUENCE_SEED,
                      "control_sampling": CONTROL_SAMPLING_SEED, "layer_matched": LAYER_MATCHED_SEED},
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
        "amendment1_joint_zero_exact_match": em_block,
        "per_head_delta_sequence_control_zero": jsonable_head_dict(delta_seq_zero),
        "per_head_delta_sequence_control_mean": jsonable_head_dict(delta_seq_mean),
    }
    if smoke:
        results["config"]["smoke_heads"] = [list(h) for h in SMOKE_HEADS]
        results["config"]["smoke_note"] = ("code-path check only: other heads' sequence Delta are 0.0 placeholders; "
                                           "the statistics in this file are meaningless")
        results["runtime_estimate"] = runtime_estimate
    results["config"]["wall_clock_seconds"] = round(time.time() - t0, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
