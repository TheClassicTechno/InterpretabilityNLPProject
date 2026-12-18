# Pre-specification J4: a format-matched sequence control that is valid for Qwen2.5

Written 2026-12-17, before any code for this analysis existed or was run.
The only thing looked at so far is the tokenizer: which candidate words are single tokens. No model output on the new data has been seen. Reported regardless of outcome.

## Question
The Qwen2.5-1.5B-Instruct copying heads look specific to copying against arithmetic: zero S = 0.218 (p = 0.009) and mean S = 0.212 (p = 0.008), corrected format. Arithmetic is not format-matched, though.

The format-matched sequence control used for GPT-2 ("x1 x2 x3 x4 . x5 x6 x7" → " x8", a successor task whose answer is never in the prompt) has only 37 valid examples under the Qwen tokenizer. The reason is that Qwen splits " 8" into a space plus a digit, which removes the numerals family.

Question: are the Qwen copying heads still specific to copying against a format-matched control of adequate size?

## Data: extended sequence pool (v2)
Same template and the same validity checks as `get_sequence_continuation_tasks`:
- every item must be one token with its leading space;
- if an inner item fails, the longest run of single-token items is kept;
- examples failing `is_valid_qa` are dropped.

Families:
- **Unchanged from v1:**
  - numerals 1–99 (invalid under Qwen);
  - months, capital letters A–Z, number words one–twenty.
- **New, acyclic (non-wrapping windows):**
  - lowercase letters a–z;
  - capitalised number words One–Twenty;
  - ordinals first–twentieth and First–Twelfth;
  - tens (ten, twenty, …, ninety, hundred);
  - Greek letter names alpha–omega (lowercase).
- **Cyclic families (windows wrap from the last item to the first):**
  - months and three-letter month abbreviations (Jan–Dec) replace the non-wrapping v1 months for this pool;
  - days of the week (Monday–Sunday) and day abbreviations (Mon–Sun).
  - Rationale for wrapping: these orderings are cyclic in ordinary use, and without wrapping a 7-item week yields no 8-item window.

Under the Qwen tokenizer the rule gives about 103 candidate examples before `is_valid_qa`, counted from tokenization only. The exact N and per-family counts are reported. The pool is deterministic: no sampling, no seed.

## Baseline match (reported, not used to tune)
- **Copying baseline for Qwen:** accuracy 0.99, mean log-probability −0.38 nats.
- **Report for the new control:** accuracy and mean log-probability, overall and per family.
- **"Close" is fixed now** as accuracy ≥ 0.90 and mean log-probability ≥ −1.0.
- If it is not close, the primary analysis still runs on the full pool, the mismatch goes in the paper, and the secondary analysis on correctly answered examples (below) carries more weight.

## Analysis (exactly as C2 in `scripts/run_camera_ready_robustness.py`)
- **Zero (primary).**
  - Sweep: pre-projection zero ablation of every head on the sequence task.
  - Inputs: the saved zero candidates [(8,3), (14,3), (18,8), (13,4), (2,3)] and the saved held-out copying deltas from `neurips/experiment_results/qwen2.5-1.5b-instruct_meanablation_results.json` (`rq2_candidate_vs_controls`).
  - Statistic: S = mean held-out copying Δ − mean sequence Δ over the candidates.
  - Null: the same statistic for 1,000 random 5-head sets (seed 42), with p = (k+1)/1001 (`contrast_vs_random`).
- **Mean (secondary).**
  - Same as zero, with mean ablation; reference means come from the copying discovery split (first 100 examples), over all non-padding positions.
  - Candidates and copying deltas come from `mean_ablation.rq2_candidate_vs_controls` of the same file.
- **Correct-only (secondary).** Both contrasts recomputed on the subset of sequence examples the unablated model answers correctly (teacher-forced exact match).
- **Per family.** Each family's candidate sequence Δ, reported descriptively.
- **GPT-2 (secondary).**
  - The same v2 pool under the GPT-2 tokenizer, with the GPT-2 zero candidates and held-out copying deltas from `gpt2_results.json`.
  - Compared with the v1 result (S = −0.035, p = 0.567). This shows whether enlarging the pool by itself changes the GPT-2 conclusion.

## Sanity checks (the run stops if any fails)
- The Qwen copying baseline log-probabilities (200 examples) match `baselines.induction_full.logprob_per_example` within 1e-4.
- The held-out copying Δ of each of the five zero candidates, recomputed, matches the saved `per_head_delta_heldout` within 1e-4.
- The same check for the five mean candidates under mean ablation, against `mean_ablation.rq2_candidate_vs_controls.per_head_delta_heldout`.
- For GPT-2, the zero-candidate check against `gpt2_results.json`.

## Device
CPU, float32, repo `.venv` (torch 2.8.0, transformers 4.57.3), matching the saved files.

## Predictions (fixed now; genuinely uncertain)
- **P1:** Qwen zero S > 0 with p ≤ 0.05 against random sets.
  - The Qwen candidates sit in layers 2–18, not in layers 0–1 like GPT-2's.
  - They are the kind of heads that support in-context copying rather than successor continuation.
- **P2:** the Qwen sequence baseline is "close" by the rule above.
- **P3:** the GPT-2 conclusion is unchanged on the v2 pool (p > 0.05).

## What would change the conclusion
- If Qwen zero S has p > 0.05, the Qwen specificity against arithmetic is format-confounded, as GPT-2's was. The paper then reports that no model's copying heads are specific against a format-matched control.
- If P1 holds only on the correct-only subset, or only for some families, the paper says so and does not claim specificity in general.

## Output
- `revision/experiment_results/qwen2.5-1.5b-instruct_sequence_control.json` and `revision/experiment_results/gpt2_sequence_control_v2.json` (mode "x").
- Logs: `revision/logs/J4_*.log`.

## Post-run note (2026-12-18, after the run; disclosure, not an amendment)
1. **Design flaw.**
   - The 7-item day cycles (days, day_abbr) wrap, so in every one of their windows the answer x8 equals x1.
   - The answer is therefore present in the prompt for 14 of the 103 Qwen examples (and 14 of the 195 GPT-2 examples). That breaks the control's defining property.
   - Months (12 items) never repeat within a window and are unaffected.
   - The flaw was missed when this pre-spec was written, and `tests/test_sequence_v2.py` even asserts such a window.
   - Direction: for Qwen, ablating the copying candidates made these examples slightly easier (candidate sequence delta −0.089 days, −0.115 day_abbr). So they raised S rather than lowered it.
2. **Status.**
   - This analysis duplicated an earlier pre-specified design on branch `task1-qwen-control`: 92 examples, which exclude any window whose answer is among x1..x7; prediction committed 2026-12-16.
   - That design is the primary Qwen sequence control.
   - This J4 result is reported only as a secondary check, with this flaw stated.
