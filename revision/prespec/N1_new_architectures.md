# Pre-specification N1: the full pipeline on architectures outside the GPT-2 family

Written 2026-12-16, before any pipeline run on these models. Nick runs it (issue #2, N1). Reported regardless of outcome.

This is a draft until Nick commits the Predictions and "What would change the conclusion" sections. That commit freezes it. Changes after that go in a dated amendment at the bottom, written before results are seen.

Revised 2026-12-16, before freezing and before any run:
- The arithmetic control is now scored as the paper scored Qwen2.5: the original format is primary, and the no-space format is a secondary rescoring.
- The scope is now the full pipeline run on GPT-2: resample ablation, the partition analysis and the format-matched sequence control were added.

## Question
Every causal result so far comes from GPT-2, DistilGPT2 and Qwen2.5-1.5B. Two of these are GPT-2 family, and Qwen2.5 shares its block layout with Llama.

Questions:
- (1) Do the RQ0-RQ3 findings hold on a GPT-NeoX model and on a small Llama-style grouped-query model?
  - RQ0: does the naive post-projection slice disagree with the pre-projection hook?
  - RQ1: where is the model on each task (floor, headroom, ceiling), and does the arithmetic floor depend on the answer format?
  - RQ2: do the selected heads beat matched head controls on held-out data, and are they specific to copying, against arithmetic and against the format-matched sequence task?
  - RQ3: does the replacement value (zero, mean, resample) change which heads are selected and whether the zero-selected heads keep their effect?
- (2) Which pattern does each new model follow? On GPT-2 the replacement value decides the result; on Qwen2.5 it barely matters.

## Models
Both are pinned to the revision the adapter tests were run against.

| Model | Revision | Layers | Query heads | KV heads | head_dim | Notes |
|---|---|---|---|---|---|---|
| `EleutherAI/pythia-410m` | `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` (final checkpoint, step 143000) | 24 | 16 | 16 | 64 | GPT-NeoX: fused per-head q/k/v, rotary on 25% of dims, parallel residual, untied embeddings |
| `HuggingFaceTB/SmolLM2-360M` | `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` | 32 | 15 | 5 | 64 | Llama: grouped-query (3 query heads per KV head), RMSNorm, SwiGLU, tied embeddings |

- Total heads: 384 (Pythia) and 480 (SmolLM2).
- "Head" means a query head throughout. In SmolLM2 one KV head is shared by 3 query heads, so a query head is the smallest unit with its own slice of the `o_proj` input.
- Settings:
  - CPU, float32, default attention implementation (SDPA), as `ModelLoader` loads them;
  - transformers 4.57.3, torch 2.8.0 (the versions of the saved GPT-2 files).
- Out of scope here:
  - the Qwen2.5-1.5B repeat (N1's third model), which needs more than the 8 GB laptop and gets its own pre-spec once compute is arranged;
  - IOI, whose reference circuit exists only for GPT-2;
  - N = 500 reruns, which are N4.

## Intervention
- Location: a forward pre-hook on the attention output projection, via `attention_modules()`.
  - Pythia: `gpt_neox.layers[l].attention.dense`.
  - SmolLM2: `model.layers[l].self_attn.o_proj`.
- In both, the installed source reshapes the attention output `[batch, seq, num_heads, head_dim]` to `[batch, seq, num_heads * head_dim]` and passes it straight to the projection. Slice h of the projection input is therefore query head h.
- Verified on the pinned weights by `tests/test_new_architectures.py`, at heads {0, middle, last} of a middle layer:
  - the hook zeroes only slice h;
  - perturbing only head h's query weights moves only slice h;
  - removing the hook restores the logits exactly;
  - the naive hook leaves the projection input untouched.
  - For SmolLM2 only: perturbing one KV head's value weights moves exactly the 3 slices of its query group.
- Replacement values, all at this location:
  - zero (primary);
  - mean: the head's mean over all non-padding positions of the copying discovery split, applied unchanged to every split;
  - resample: the head's slice from a different copying example in the same split with the same per-word token signature, so every position plays the same role.
- The naive post-projection slice is run only for the RQ0 comparison.

## Data
Same generators and seeds as the saved GPT-2 files.
- **Copying (target):** `get_induction_tasks`, seed 0, N = 200.
  - discovery = examples 0-99; held-out = examples 100-199.
  - Both tokenizers build the full 80-word single-token pool.
- **Arithmetic (off-target control):** `get_arithmetic_control_tasks`, seed 1, N = 200, max operand 20, answer " <a+b>".
  - Pythia tokenizes " 24" as one token.
  - SmolLM2 splits it into a bare space plus one token per digit (`['Ġ', '2', '4']`), the same split the paper found for Qwen2.5.
  - All 200 questions remain valid with the answer written without the leading space ("24"), for both tokenizers.
- **Ordered-sequence continuation (format-matched control):** `get_sequence_continuation_tasks`, all non-wrapping windows.
  - Pythia: N = 129 (92 numerals, 19 letters, 13 number words, 5 months), the same items as GPT-2.
  - SmolLM2: N = 37 (19 letters, 13 number words, 5 months).
    - SmolLM2 splits every numeral into a bare space plus digits, so the generator drops all 92 numeral windows.
    - The SmolLM2 contrast therefore rests on 37 examples and has no numerals. It is reported with that N and that composition.

## Arithmetic answer format (as the paper handled Qwen2.5)
Both scores are kept for both models.
- **Primary, original format (" 24").** All pipeline numbers use this format: the RQ1 baseline, the arithmetic specificity contrast, and the partition analysis. This is what the paper's Qwen2.5 table reports.
- **Secondary, no-space format ("24"), same 200 questions.**
  - For both models, as `scripts/diagnose_arithmetic_format.py` did for GPT-2, DistilGPT2 and Qwen2.5 (no ablation):
    - exact match in the no-space format;
    - how often the first answer token is predicted;
    - how often the remaining answer tokens are predicted given the gold prefix;
    - the most frequent argmax at the first answer position.
  - For SmolLM2 only, the full rescoring of `scripts/run_qwen_arith_corrected_format.py`:
    - per-head arithmetic Delta over all heads under zero and mean ablation;
    - the specificity of the same zero- and mean-selected candidates, against the same 1,000 random head sets;
    - the original-format specificity next to it;
    - the Pearson r between original- and no-space-format per-head arithmetic Delta.
  - Examples that fail `is_valid_qa` in the no-space format are dropped and counted (none expected; see Data).

## Analyses (per model)
All statistics, seeds and control procedures are those of the existing scripts:
- Top 5 by mean discovery Delta.
- 1,000 random 5-head sets (seed 42) and 1,000 layer-matched sets (seed 43).
- One-sided p = (k+1)/1001.
- Percentile bootstrap CIs, 2,000 resamples over examples.
- Control ranges are the 5th-95th percentile of the draws.

A. **Main pipeline, zero and mean** (`run_neurips_experiments.py --ablation mean`).
   - RQ1 baselines: exact match and log-probability on copying and arithmetic.
   - RQ0:
     * naive vs pre-projection per-head discovery Delta over all heads;
     * Pearson r, Spearman rho, mean |difference|, top-5 overlap.
   - RQ2, under zero and under mean:
     * the candidates' held-out Delta against both controls;
     * discovery-vs-held-out Spearman over all heads;
     * arithmetic specificity S = held-out copying Delta - arithmetic Delta, against random sets.
   - Zero vs mean:
     * per-head Pearson and Spearman on discovery;
     * top-5 overlap;
     * the held-out Delta of the zero-selected heads under mean ablation.
B. **Robustness** (`run_camera_ready_robustness.py`, C1 and C2).
   - C1: 20 random 100/100 partitions (seeds 1000-1019), zero ablation.
     * Per partition: selection, both head controls, rank stability, arithmetic specificity.
     * Reported: how often the original candidates are reselected, and the distribution of p-values.
   - C2: the sequence task.
     * Baseline exact match and log-probability.
     * The zero-selected candidates' Delta on it against random sets.
     * Their specificity (held-out copying Delta - sequence Delta) against random sets (primary).
     * The same for the mean-selected candidates under mean ablation (secondary).
C. **Resample ablation** (`run_resample_copying.py`, R1-R4).
   - R1: held-out resample Delta of the zero-selected candidates against both controls (source seed 2).
   - R2: selection under resample, with the held-out Delta against both controls.
   - R3: per-head Pearson r of resample with zero and with mean, on discovery, and top-5 overlaps.
   - R4: R1 and R2 repeated with source seeds 3 and 4.
   - Examples with no same-signature partner in their split are excluded and counted. The tokenizer check found 1 such example on Pythia (in discovery, as on GPT-2) and none on SmolLM2.
D. **Arithmetic answer format**: as specified in the section above.

## Sanity checks (each step stops if its check fails)
- **Before loading either new model:** recompute GPT-2 zero ablation on copying (seed 0, N = 200). Every per-head held-out Delta must match `neurips/experiment_results/gpt2_results.json` -> `rq2_candidate_vs_controls.per_head_delta_heldout` to within 1e-4. There are no saved numbers for the new models, so this checks the shared code path.
- **Before step A:** `tests/test_new_architectures.py` and the full suite pass on the commit that is run.
- **Within step A:** the unablated per-example log-probabilities are computed twice and must be identical. The baseline must also be the same under every ablation method (the pipeline's existing assert).
- **Steps B, C and D** each first reproduce numbers from that model's step-A output file, as the existing scripts do against the saved GPT-2 files:
  - B: the original partition's per-head held-out and arithmetic Delta, within 1e-4.
  - C, as `run_resample_copying.py` does:
    - the unablated per-example copying log-probabilities match the step-A file;
    - resampling an example from itself leaves its log-probability unchanged;
    - source and target batches are token-aligned.
  - D: the original-format arithmetic baseline and the candidates' arithmetic Delta, within 1e-3, as in the Qwen2.5 rescoring.

## Prediction (Nick, written 2026-12-18, before any N1 run)
1. Shortcut vs correct hook: the two pick completely different heads on both models (top-5 overlap ≤ 1/5, low per-head correlation), as on GPT-2 and Qwen.
2. Top 5 vs controls: the top 5 copying heads beat both random and same-layer controls (p ≤ 0.05) on both models.
3. Specificity vs arithmetic: borderline on both models, near p = 0.05 rather than clearly established, given smaller models and samples.
4. Mean replacement: Pythia shares about 1 of 5 heads with the zero-ablation top 5 (GPT-2-like); SmolLM2 shares about 3–4 of 5 (Qwen-like). Reasoning: Pythia is closer to GPT-2 in design and training scale; SmolLM2 is modern and trained on far more data, like Qwen.
5. Resample: in between overall. On Pythia, resample behaves closer to mean (the zero-picked heads lose most of their effect); on SmolLM2, closer to zero (they keep most of it).
All other analyses (baselines, sequence task, 20 random splits, layer locations) are exploratory, with no prediction.

In full, these analyses from the Analyses section are exploratory, with no prediction:
- A, RQ1: all baselines (exact match and log-probability on copying and arithmetic).
- A, RQ0: Spearman rho and mean |difference|. Prediction 1 and its rule use the top-5 overlap and the Pearson r.
- A, RQ2: the discovery-vs-held-out Spearman over all heads.
- A, RQ2 under mean ablation: the mean-selected heads against both controls, and their arithmetic specificity. Predictions 2 and 3 are about the zero-selected heads.
- A, zero vs mean: the per-head Pearson and Spearman on discovery.
- The layers in which the selected heads lie, under every replacement value.
- B, C1: the 20 random partitions.
- B, C2: the sequence task, its baseline and both contrasts (zero and mean).
- C, R2: selection under resample.
- C, R3: the per-head correlations and overlaps of resample with zero and mean. They describe "in between overall" in prediction 5, which sets no threshold.
- C, R4: source seeds 3 and 4.
- D: the whole arithmetic answer-format step, for both models.

## What would change the conclusion
- Shortcut confound: generalizes to a model if top-5 overlap ≤ 2/5 and per-head r < 0.5; does not if overlap ≥ 4/5 or r ≥ 0.8; otherwise partial.
- Top 5 vs controls: the heads "matter" only if p ≤ 0.05 against both random and same-layer controls. Failing means no small head set was found for that model, reported as a finding, not a method failure.
- Specificity: established only if the arithmetic contrast has p ≤ 0.05. The sequence task is supporting evidence; SmolLM2's 37-item, no-numeral version counts as weaker evidence.
- Replacement value: the replacement "changes the result" if the mean-picked top 5 share ≤ 2 heads with zero's, or the zero-picked heads keep < 50% of their effect under mean, or the zero-picked heads' resample p > 0.05.
- Each model is judged separately, with Holm correction across the two models within each test family, as in J2.
- If the two models disagree, that is reported as model dependence, consistent with the paper's statement that baseline dependence must be checked per model. It does not overturn RQ3.

## Decided at freezing (2026-12-18)
- The SmolLM2 sequence control is accepted at N = 37 with no numerals (see Data). It is reported as a reduced task and counts as weaker evidence than the 129-item Pythia version.

## Output
One file per model and step, each opened with mode "x" and never overwritten. `neurips/experiment_results/` is only read.
- `revision/experiment_results/<model>_n1_pipeline.json` (A)
- `revision/experiment_results/<model>_n1_robustness.json` (B)
- `revision/experiment_results/<model>_n1_resample_copying.json` (C)
- `revision/experiment_results/<model>_n1_arith_format.json` (D)

Here `<model>` is `pythia-410m` or `smollm2-360m`.

## Code location
- `attention_modules()` in `src/ablation.py`: the GPT-NeoX branch is new; SmolLM2 uses the existing Llama/Qwen2 branch.
- Tests: `tests/test_new_architectures.py`.
- Run script (to be written): `scripts/run_new_architectures.py`, with one stage per step A-D.
  - It reuses the functions of the existing scripts. It does not call them as they stand, because:
    - `run_neurips_experiments.run()` opens its output with mode "w" and defaults to `neurips/experiment_results/`;
    - the robustness and resample scripts read their reference numbers from `neurips/experiment_results/` and accept only GPT-2 and DistilGPT2.
- One model is loaded at a time (8 GB laptop, about 1.9 GB peak per model in the tests).

## Outcomes vs predictions (written 2026-12-20, after both runs)

Everything above this section is unchanged since the freeze in 681e3c2. This section grades the five predictions and the decision rules against the results. Nothing here changes them.

Runs and files:
- Both models were run with `scripts/run_new_architectures.py` as committed in 0cc12c5, steps A-D.
- Pythia-410M results: commit d82deb4. SmolLM2-360M results: commit 0a512d2.
- Holm correction and decision rules: `run_new_architectures.py --summarize`, saved to `revision/experiment_results/n1_summary.json`.
- Every sanity check passed on both models, with a maximum deviation of 0.00e+00 (GPT-2 reproduction, B, C (i) and (ii), D).
- Resample exclusions were as expected: 1 discovery example on Pythia (index 63), none on SmolLM2.
- All p-values are one-sided, p = (k+1)/1001, so the smallest possible value is 0.001. "Holm" means adjusted across the two models within one test family.

### Summary

| Prediction | Pythia-410M | SmolLM2-360M | Grade |
|---|---|---|---|
| 1. Shortcut and correct hook pick different heads | overlap 0/5, r = 0.066 | overlap 1/5, r = 0.250 | Held |
| 2. Top 5 beat random and same-layer controls | p = 0.001 and 0.001 | p = 0.001 and 0.001 | Held |
| 3. Arithmetic specificity borderline, near p = 0.05 | p = 0.001 | p = 0.007 | Failed |
| 4. Mean shares about 1/5 (Pythia) and 3-4/5 (SmolLM2) with zero | 4/5 | 5/5 | Failed |
| 5. Resample in between; Pythia closer to mean, SmolLM2 closer to zero | keeps 38% | keeps 144% | Partially held |

No prediction was untestable.

### Prediction 1: held on both models
- Pythia: top-5 overlap 0/5; per-head Pearson r = 0.066 (Spearman 0.037).
- SmolLM2: top-5 overlap 1/5; per-head Pearson r = 0.250 (Spearman 0.164).
- Both are within "overlap ≤ 1/5". The prediction gave no number for "low per-head correlation"; both r values are below the 0.5 of the decision rule.

### Prediction 2: held on both models
Zero-selected top 5, held-out Delta against 1,000 random and 1,000 same-layer sets.
- Pythia: Delta = 0.664 (95% CI 0.564 to 0.766). Random: mean 0.018, 95th percentile 0.086, p = 0.001. Same-layer: mean 0.0003, 95th percentile 0.044, p = 0.001.
- SmolLM2: Delta = 1.570 (95% CI 1.306 to 1.828). Random: mean 0.026, 95th percentile 0.172, p = 0.001. Same-layer: mean 0.236, 95th percentile 0.422, p = 0.001.
- Holm-adjusted p = 0.002 for every one of these four tests.

### Prediction 3: failed on both models
The prediction was a borderline result near p = 0.05, not clearly established. Specificity was clearly established on both.
- Pythia: S = 0.508 (random 5th to 95th percentile -0.077 to 0.105), p = 0.001, Holm p = 0.002.
- SmolLM2: S = 0.468 (random 5th to 95th percentile -0.160 to 0.191), p = 0.007, Holm p = 0.007.

### Prediction 4: failed
- Pythia: the mean-selected top 5 share 4 of 5 heads with the zero-selected top 5, not about 1. This half failed. Zero and mean also agree closely per head on discovery (Pearson r = 0.960).
- SmolLM2: the two top 5 sets are identical, 5 of 5, which is outside the stated 3-4. As written, this half also failed (see Exceptions).
- The predicted contrast between the models (Pythia GPT-2-like, SmolLM2 Qwen-like) did not appear. Both are Qwen-like on this measure.

### Prediction 5: partially held
The prediction has three parts. R3 describes "in between overall", which has no threshold, so that part is graded on the measures R1 and R3 report.

Fraction of the zero-selected heads' held-out effect kept under each replacement (zero = 100% by definition):

| | Zero | Mean | Resample (seed 2) |
|---|---|---|---|
| Pythia | 100% (Delta 0.664) | 75% (0.496) | 38% (0.254) |
| SmolLM2 | 100% (1.570) | 132% (2.080) | 144% (2.259) |

Per-head Pearson r on discovery: Pythia zero-mean 0.960, resample-zero 0.699, resample-mean 0.798. SmolLM2 zero-mean 0.834, resample-zero 0.850, resample-mean 0.880.

- Pythia, "closer to mean (the zero-picked heads lose most of their effect)": the stated consequence held. The heads keep 38% under resample, and the same held at source seeds 3 and 4 (Delta 0.265 and 0.254). Resample is also closer to mean than to zero per head (0.798 vs 0.699). Held.
- SmolLM2, "closer to zero (they keep most of it)": the heads keep most of their effect (144%), so the stated consequence held. But resample is not closer to zero than to mean on either measure: per head r is 0.850 with zero and 0.880 with mean, and 144% is further from zero's 100% than from mean's 132%. Held for "keep most of it", failed for "closer to zero".
- "In between overall": failed on Pythia. Resample is not between zero and mean there; it is the outlier. It keeps less than mean (38% vs 75%), agrees less with either one per head than they agree with each other (0.699 and 0.798 vs 0.960), and its top 5 share only 1 head with zero's and 1 with mean's, while zero and mean share 4. On SmolLM2 it is mixed: per head, resample agrees with each more than they agree with each other, and all three select the same 5 heads, but the fraction kept (144%) is outside the zero-mean range.

### Decision rules ("What would change the conclusion")

| Rule | Pythia-410M | SmolLM2-360M |
|---|---|---|
| Shortcut confound | Generalizes (0/5, r = 0.066) | Generalizes (1/5, r = 0.250) |
| Top 5 vs controls | Heads matter (Holm p = 0.002, 0.002) | Heads matter (Holm p = 0.002, 0.002) |
| Specificity | Established (Holm p = 0.002) | Established (Holm p = 0.007) |
| Replacement value changes the result | No | No |

Replacement value, the three conditions:
- Mean top 5 share ≤ 2 with zero's: Pythia 4, SmolLM2 5. Not met.
- Zero-picked heads keep < 50% under mean: Pythia 75%, SmolLM2 132%. Not met.
- Zero-picked heads' resample p > 0.05: Pythia raw p = 0.008 (Holm 0.008), SmolLM2 0.001 (Holm 0.002). Not met.

Supporting evidence for specificity, the sequence task (C2, zero-selected heads, specificity against random sets):
- Pythia (N = 129): S = 0.148, p = 0.003.
- SmolLM2 (N = 37, no numerals, weaker evidence as decided at freezing): S = 0.295, p = 0.001.

Model dependence: the two models reach the same verdict on all four rules, so none is reported. On question (2), both new models follow the Qwen2.5 pattern under the frozen rule: the replacement value does not change the result.

### Exceptions to the grades above
- Prediction 4, SmolLM2: 5/5 is one head outside "about 3-4" and on the predicted (Qwen-like) side. If "about 3-4" is read to include 5, this half held. Prediction 4 still fails overall because of Pythia.
- Prediction 5, SmolLM2, "closer to zero": the difference in per-head r is small (0.850 vs 0.880).

### Post-hoc observations (not predicted; not part of any decision rule)
1. Pythia under resample. The zero-selected heads keep only 38% of their effect, which is reading "C" under the camera-ready R1 reading rule (p ≤ 0.05 but less than half the zero effect). The frozen replacement-value rule tests only resample p > 0.05, and p = 0.008, so the rule says the result does not change. On this model, resample removes most of the effect even though the rule is not triggered.
2. SmolLM2's selected heads all sit in layer 0 (heads 0, 1, 2, 6 and 9), under zero, mean and resample. Pythia's sit in layers 4, 5, 7 and 8. (Layer location was listed as exploratory.)
3. SmolLM2's heads also damage the control tasks heavily. Mean arithmetic Delta of the five heads is 1.101 against held-out copying Delta 1.570, and sequence-task Delta is 1.275. Specificity passes, but the heads are far from copying-only. For Pythia the arithmetic Delta is 0.156 against 0.664.
4. On SmolLM2 the zero-selected heads have a larger effect under mean (132%) and resample (144%) than under zero. Head (0, 2) goes from 2.058 under zero to 4.538 under mean.
5. SmolLM2's mean-selected heads fail the sequence specificity contrast under mean ablation: S = -0.182, p = 0.959. They damage the sequence task (Delta 2.262) more than held-out copying (2.080). This was the secondary C2 contrast, listed as exploratory. Pythia's passes (S = 0.212, p = 0.001).
6. Both models score 0% exact match on arithmetic in the original format (log-probability -7.133 on Pythia, -3.855 on SmolLM2), so the arithmetic contrast is against a task at floor. In the no-space format they score 9.5% and 17.0%. SmolLM2's no-space rescoring gives zero-selected specificity S = 0.942, p = 0.002 (original format 0.468, p = 0.007).
7. The 20 random partitions (C1) agree with the main split on both models: p ≤ 0.05 against random, same-layer and arithmetic controls in 20/20 partitions each, and the reselected top 5 share at least 3 heads (Pythia) and 4 heads (SmolLM2) with the original candidates.
