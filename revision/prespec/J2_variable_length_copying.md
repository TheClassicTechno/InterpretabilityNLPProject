# Pre-specification J2: variable-length copying (positional-shortcut test)

Written 2026-12-13, before any code for this analysis existed or was run.
Requested in review of an earlier version. Reported regardless of outcome.

## Question
Four of the five GPT-2 zero-selected copying heads, (0,0), (0,7), (1,3) and (0,10), are in layers 0 and 1.

In the copying task "w1 w2 w3 w4 . w1 w2 w3" -> " w4", the answer is always 4 tokens before the position where it is predicted. A head that attends to a fixed offset could therefore solve the task without matching the repeated prefix.

Question: do the selected heads keep their effect when the offset varies, and does selection on variable-length data pick the same heads?

## Data
- Variable-length copying: "w1 ... wL . w1 ... w(L-1)" -> " wL", with L in {3, 4, 5, 6}.
  - The words are distinct and drawn from the same single-token pool as the original task (`_build_word_pool`).
  - Every example must pass `is_valid_qa`.
- Positions:
  - The answer is predicted at position 2L-1 and appears at position L-1.
  - The offset is therefore L, i.e. 3 to 6.
  - L = 4 reproduces the original format.
- Size: 50 examples per L (200 in total), generated with `random.Random(100 + L)`, one generator per L.
  - These seeds are new; the original task used seed 0, so the examples are new draws.
- Split, stratified by L:
  - discovery = the first 25 examples of each L (100 in total);
  - held-out = the last 25 of each L (100 in total).

## Models
- GPT-2 small (primary).
- DistilGPT2 (secondary).
- Settings:
  - zero ablation at the pre-projection location;
  - CPU;
  - the same package versions as the saved files.

## Analyses
A. **Transfer of the saved primary candidates.**
   - Candidates: the five heads in `<model>_results.json` -> `rq2_candidate_vs_controls.candidate_heads`.
   - Statistic: their mean held-out effect (Delta, nats) on variable-length (VL) copying.
   - Comparisons: the same 1,000 random 5-head sets (seed 42) and 1,000 layer-matched sets (seed 43).
   - p-value: p = (k+1)/1001.
   - Per-L analysis:
     * the candidates' mean Delta on the 25 held-out examples of each L, with a bootstrap 95% CI (2,000 resamples, seed 0);
     * a p-value against the random sets for each L, with a Holm correction over the 4 values of L.
B. **Reselection.**
   - Selection: top 5 by mean discovery Delta on VL copying.
   - Reported:
     * the overlap with the saved primary candidates;
     * the held-out effect against both controls;
     * the Spearman correlation between the discovery and held-out effects of all heads.
C. **Specificity of the reselected heads against the sequence control.**
   - S = mean held-out VL Delta - mean sequence-control Delta, against random sets.
   - The sequence control has a fixed length, so this contrast is secondary.
   - Unablated log-probabilities are reported next to it.
D. **Baselines.**
   - Exact match and mean log-probability for each L.

## Sanity check (the run stops if it fails)
- Recompute the original copying task (seed 0, N = 200) with zero ablation.
- Every per-head held-out Delta must match `rq2_candidate_vs_controls.per_head_delta_heldout` in the saved file to within 1e-4.

## Predictions (fixed now)
- P1 (GPT-2): the primary candidates beat both controls on VL held-out data (p <= 0.05).
- P2 (GPT-2): their per-L effect beats random sets (Holm-adjusted p <= 0.05) at every L. A fixed-offset reading predicts the effect concentrates at L = 4.
- P3: reselection shares at least 4 of 5 heads with the primary candidates.

## What would change the conclusion
- If the per-L effect at L != 4 is no larger than random sets (Holm-adjusted p > 0.05) while L = 4 remains significant, the positional-shortcut reading is supported. The paper then states that the early-layer heads track a fixed offset, not copying.
- If P1-P3 hold, the positional-shortcut explanation is ruled out for this template. The reading stays "disrupts input format shared by both tasks" (from the sequence control), now with the positional explanation ruled out.

## Output
`revision/experiment_results/<model>_variable_length_copying.json` (mode "x"; never overwritten).

## Amendment 1 (2026-12-13, before any run; found by a unit test)
- 27 of the 80 pool words split into two tokens when they have no leading space. Only the first word of a prompt has no leading space, so the prompt is 1 token longer when that word splits.
- The original task is affected too: GPT-2 copying prompts plus answer are 9 tokens (138), 10 (61) or 11 (1).
- The "positions 2L-1 and L-1" stated above therefore hold only when w1 is one token. Otherwise both positions shift by +1.
- The offset from the prediction position back to the answer is L in every case, because the second w1 always carries a space and is one token. The design and every analysis are unchanged. Only the description of positions is corrected.
