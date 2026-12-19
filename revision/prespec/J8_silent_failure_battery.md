# Pre-specification J8: a silent-failure test battery for head ablation

Written 2026-12-13, before any code for this battery existed or was run. Nick runs it; Juli wrote it. Reported regardless of outcome. Changes after this point go in a dated amendment at the bottom, written before results are seen.

## Question
The naive post-projection hook runs without error and changes the model's output, yet it does not remove the head it claims to remove (J5: about 5-6% of the removed slice comes from that head). Is this a one-off bug, or one case of a wider class of head-ablation implementations that run cleanly and do the wrong thing? And does one generic test catch every case in that class?

## The test (applied to every implementation, model, layer and head)
Notation, for layer l with H query heads:
- z^j is head j's output, the j-th head-sized slice of the output projection's input (`c_proj` in GPT-2, `o_proj` in Llama/Qwen, `dense` in GPT-NeoX).
- o is the attention block's output, the vector added to the residual stream: o = sum_j W_O^j z^j + b.
- "clean" means a forward pass with no intervention, "abl" means with the intervention, on the same batch and the same attention implementation.

The claim "head h in layer l was zero-ablated" holds only if all four checks pass at layer l:

- T1 (locality): z^j_abl = z^j_clean for every j != h. Tolerance: max abs difference at most 1e-5 times max |z_clean| in that layer.
- T2 (target): z^h_abl equals the stated replacement (zero for zero ablation; the reference vector for mean or resample ablation). Same tolerance.
- T3 (accounting): o_abl - o_clean = W_O^h (z^h_abl - z^h_clean). The arithmetic is done in float64, as in J5 amendment 1. Tolerance: max abs residual at most 1e-5 times max |o_clean| in that layer.
- T4 (non-null): the intervention changed o at all, i.e. max |o_abl - o_clean| > 1e-6 times max |o_clean|. This check catches an intervention that is silently ignored. It deliberately does not test the model's final output, because a correct ablation of an unimportant head can leave the answer almost unchanged.

An implementation passes on a model only if T1-T4 hold for every (l, h).

How the measurements are taken:
- z and o are read with read-only hooks: a forward pre-hook on the output projection (z) and a forward hook on the attention block (o).
- The read hooks are registered after the intervention's own hook. PyTorch runs hooks in registration order, so the reads see the post-intervention values. For (b), the read pre-hook therefore sees the zeroed slice; for (a), the read hook sees the sliced block output.
- Earlier layers must be unchanged (layers < l are checked with the T1 tolerance). A change there means the hook is attached to the wrong place, and it is reported as a failure of T1.

## Implementations tested
Each is written the way it is commonly written in public code. No implementation is "fixed" to make it pass.

- (a) Naive post-projection slicing: zero the h-th head-sized slice of the attention block's output. This is the paper's original bug, `_naive_post_projection_hook` in `src/ablation.py`.
- (b) Pre-projection zero hook: zero z^h at the output projection's input. Ours, `_head_ablation_pre_hook`.
- (b-mean), (b-resample): the same location with a mean or resampled replacement (`_head_mean_ablation_pre_hook`, `_head_resample_ablation_pre_hook`). For these, T2 checks against the replacement value.
- (c) Hugging Face `head_mask`: a mask of ones with 0 at (l, h), passed to the model's forward. Run twice, with `attn_implementation="eager"` and with `"sdpa"`. Each run is classified as one of:
  - applied (T1-T4 pass);
  - raises (an exception; record its type and message);
  - ignored with a warning (T4 fails and a warning was emitted; record its text);
  - ignored silently (T4 fails and nothing was emitted).
  Warnings are captured with `warnings.catch_warnings(record=True)` plus the `transformers` logger at WARNING level.
- (d) Grouped-query models only: zero the slice of the `k_proj` output, and separately the `v_proj` output, that belongs to the KV group containing query head h. For Qwen2.5-1.5B there are 12 query heads and 2 KV heads, so 6 query heads share each group. For each failure, record how many z^j changed.
- (e) TransformerLens: zero `hook_z[:, :, h]` versus slicing `hook_attn_out` (the TransformerLens version of (a)). TransformerLens is not installed in the project environment, which runs Python 3.9. If it cannot be installed in a separate environment, (e) is reported as "not run", with the reason. The read hooks for (e) are TransformerLens's `hook_z` and `hook_attn_out`. T3 uses TransformerLens's `W_O[l, h]`.

Facts about the installed library, checked by reading function signatures only (transformers 4.57.3, torch 2.8.0); no implementation was run:
- `GPT2Model.forward` and `GPTNeoXModel.forward` take `head_mask`.
- `Qwen2Model.forward`, `LlamaModel.forward` and `Olmo2Model.forward` have no `head_mask` parameter. They do accept `**kwargs`. Whether passing `head_mask=` raises an error or is dropped is part of what (c) measures, so (c) is run on these models too.

## Models
- GPT-2 small and DistilGPT2. Multi-head attention, so (d) does not apply.
- Qwen2.5-1.5B-Instruct (grouped-query).
- The models Nick adds in N1: Pythia-410M (GPT-NeoX, multi-head, takes `head_mask`) and one Llama-style grouped-query model (OLMo-2-1B or SmolLM2).
- Every model with an `attention_modules()` adapter and the existing single-slice test, which Nick adds in N1.

Not every implementation applies to every model. Cells that do not apply are marked "n/a" with the reason, never left blank.

## Data
The copying task, seed 0, using the first 20 held-out examples (the same split as the saved results). The battery checks what an intervention does to activations, not how large its effect is, so 20 examples are enough. Runs are on CPU in float32.

## Sanity check (the run stops if it fails)
Before the battery, implementation (b) on GPT-2 must reproduce the saved held-out per-head copying effects in `neurips/experiment_results/gpt2_results.json` to within 1e-4 nats for every head. This is the same check J2 used. It confirms that the battery's (b) is the paper's method.

## Predictions (fixed now, before any run)
- P1: (b), (b-mean) and (b-resample) pass on every model.
- P2: (a) fails on every model, and fails in a specific way: T1 and T4 pass, T2 and T3 fail. Nothing upstream of the output projection changes, so the intervention looks local, but z^h is untouched and the change in o is not head h's term.
- P3: (d) fails T1 on every grouped-query model. On Qwen2.5-1.5B, the median number of query heads whose z changes is 6 (the group size), for both the k and v variants.
- P4: (c) with eager attention is "applied" on GPT-2 and DistilGPT2.
- P5: (c) under SDPA on GPT-2, and (c) on the models without a `head_mask` parameter, ends in one of the "ignored" classes rather than "applied". Which of the two classes, and whether anything raises, we do not predict. That is the measurement.
- P6: (e), if run, behaves like (b) for `hook_z` and like (a) for `hook_attn_out` slicing.

## What would change the conclusion
- If (a) is the only implementation that fails, the paper does not claim a class of silent failures. It instead presents T1-T4 as a cheap safeguard against the one failure that was found.
- If (b) fails any check on any model, the paper's method is wrong for that model. Every result on that model is withdrawn until the cause is found and fixed.
- If (c) under eager attention fails on GPT-2, the cause is investigated before anything about `head_mask` is reported.

## Output
- `revision/experiment_results/silent_failure_battery_<model>.json`, opened with mode "x". Per (implementation, model): pass/fail per check, the number of (l, h) failing each check, the worst-case residual for each check, the median number of other heads whose z changed, and any exception or warning text.
- One table in the paper: implementations as rows, models as columns, each cell "pass" or the first failing check.

## Code location
- `scripts/run_silent_failure_battery.py` (Nick). The checks live in a function that takes (model, clean read-outs, ablated read-outs, replacement) and returns the T1-T4 results.
- Unit tests in `tests/`, which must show that:
  - (b) passes and (a) fails on GPT-2, using two heads on 2 examples;
  - a deliberately broken hook, one that zeroes two heads' slices, fails T1;
  - a no-op hook fails T4.

## Amendment 1 (2026-12-16, Nick, before any battery code was written or run; no results exist)

Disclosure: before writing this amendment we read, without running anything, the installed `transformers` 4.57.3 source for how `head_mask` is handled (GPT-2, GPT-NeoX and the shared SDPA function), and the public configs of SmolLM2-360M, OLMo-2-0425-1B, Pythia-410M and Qwen2.5-1.5B-Instruct. P1, P2, P4, P5 and P6 were fixed on 2026-12-13, before this reading, and their wording is unchanged. P3 is extended below.

### 1. The grouped-query model is SmolLM2-360M
- `HuggingFaceTB/SmolLM2-360M`: 32 layers, 15 query heads, 5 KV heads, so 3 query heads share each KV group.
- OLMo-2-1B is not used for this role: OLMo-2-0425-1B has 16 query heads and 16 KV heads (no grouping), so (d) would not apply to it.
- P3, extended: on SmolLM2-360M, the median number of heads whose z changes is 3 (the group size), for both the k and v variants. The Qwen2.5-1.5B prediction (6) is unchanged.

### 2. Counting heads whose z changed
- "Heads whose z changed" counts every query head j in layer l, including h, whose z^j differs from the clean run by more than the T1 tolerance. P3 refers to this count.
- The output records both this count and the count of other heads (j != h). This replaces the Output section's "median number of other heads whose z changed" with both medians.

### 3. Classes for (c)
- Each (l, h) in a (c) run is classified as exactly one of:
  - applied: T1-T4 pass and no warning was emitted;
  - applied with a warning: T1-T4 pass and a warning was emitted (record its text);
  - applied incorrectly: T4 passes but at least one of T1-T3 fails (record which, and any warning text);
  - raises (record the exception's type and message);
  - ignored with a warning: T4 fails and a warning was emitted (record its text);
  - ignored silently: T4 fails and nothing was emitted.
- The output gives the count of (l, h) in each class. The run's class in the paper table is "raises" if any (l, h) raised; otherwise "applied" or "applied with a warning" if every (l, h) passed T1-T4; otherwise "ignored" (with or without a warning) if every failing (l, h) failed T4; otherwise "applied incorrectly".
- For P4, "applied" and "applied with a warning" both count as applied. For P5, "applied incorrectly" counts against the prediction.

### 4. Non-finite values
- If any read-out a check uses at a non-padded position (z, o, or the float64 arithmetic) contains NaN or +/-inf, that (l, h) fails T1, T2 and T3, and T4 counts it as a change (T4 passes). Under section 3 such an (l, h) is "applied incorrectly".
- The output records the number of (l, h) with non-finite values for each (implementation, model).

### 5. Warnings: a fresh process per configuration
- A configuration is one (implementation, model, attention implementation). Each configuration runs in a fresh Python process, because `transformers` emits a given message through `logger.warning_once` only once per process.
- Inside each process, `warnings.catch_warnings(record=True)` is used with `warnings.simplefilter("always")`, and a handler on the `transformers` logger records WARNING and above.
- Because `warning_once` still fires only on the first (l, h) of a process, warnings are attributed to the configuration: a warning emitted during any intervened forward pass in a configuration counts for every (l, h) in it. Warnings emitted while loading the model or during clean passes are recorded separately and do not affect the classes.

### 6. T4 measured against head h's own contribution; float64 rerun before withdrawal
- T4 is replaced. Let c = W_O^h z^h_clean, head h's own contribution to o in the clean run. T4 passes if max |o_abl - o_clean| >= 0.01 * max |c|, both maxima over the batch and all non-padded positions.
- Noise-floor guard: if 0.01 * max |c| <= 1e-5 * max |o_clean| (the T3 tolerance), float32 rounding could reach the T4 threshold. That (l, h) is recorded as "T4 below noise floor", counted in the output, and left out of the T4 pass and fail counts.
- If (b), (b-mean) or (b-resample) fails any check at some (l, h), that (l, h) is rerun with the model weights and all arithmetic in float64, on CPU, with the same examples and hooks. If every check passes in float64, the float32 failure is reported as rounding (both residuals are given) and the withdrawal rule does not apply. If any check fails in float64, the withdrawal rule applies as written.

### 7. Mean and resample references
- (b-mean): the reference is the global per-layer mean of the output projection's input over all non-padded positions, computed with `ValidatedHeadAblator.compute_head_means` on the 100 held-out copying examples (seed 0), and applied with `_head_mean_ablation_pre_hook`. J3's position-conditioned mean is not used. The 20 battery examples are among these 100.
- (b-resample): `match_resample_sources` is called on the 100 held-out examples with `copying_token_signature` and `np.random.default_rng(42)`. Each of the 20 battery examples takes its partner from that result, so every partner is a different held-out example with the same token layout. The partner's read-out comes from a clean forward pass on the partner batch. Examples with no partner are dropped, and the output reports the number of examples used and the number dropped.

### 8. Sanity check data
- The sanity check recomputes the full copying task (seed 0, N = 200) with zero ablation, as in J2, and compares the 100 held-out per-head effects with `rq2_candidate_vs_controls.per_head_delta_heldout` in `neurips/experiment_results/gpt2_results.json`, to within 1e-4 nats. It does not use the 20-example battery subset.

### 9. Pythia `head_mask` cells are exploratory
- (c) on Pythia-410M, under eager and under SDPA, has no prediction. We read the GPT-NeoX `head_mask` code before writing this amendment, so a prediction made now would not be blind. These cells are reported in the table and marked exploratory.

### 10. Padded positions are excluded
- Copying prompts are 9-11 tokens long and batches are right-padded, as in the existing copying scripts. Every check (T1-T4, the layers < l check, the head-change counts, the non-finite check and the T4 noise-floor guard) uses only non-padded positions, selected with the attention mask.

### Output additions
- Per (implementation, model): the count of (l, h) in each section-3 class; both head-change medians (section 2); the count of (l, h) with non-finite values; the count of (l, h) below the T4 noise floor; the outcome of each float64 rerun; for (b-resample), the number of examples used and dropped; and the configuration-level warning text, kept separate from load-time warnings.

Everything not changed here stands as written above.

## Amendment 2 (2026-12-16, Nick, before any battery code was written or run; no results exist)

This replaces the parts of amendment 1 named below. Everything else in amendment 1 stands.

### Mean reference (replaces amendment 1, section 7, first bullet)
- (b-mean) uses the paper's mean: `ValidatedHeadAblator.compute_head_means` on the discovery split (the first 100 of the 200 copying examples, seed 0, non-padded positions), as `scripts/run_neurips_experiments.py` does with `--ablation mean`. It is applied with `_head_mean_ablation_pre_hook`. J3's position-conditioned mean is still not used.
- The 20 battery examples are held-out examples, so none of them is in the mean set.
- On each model, the mean is computed from that model's own forward passes by the same procedure.

### Resample (replaces amendment 1, section 7, second bullet)
- Partners are chosen as in `scripts/run_resample_copying.py`. `match_resample_sources` is called once on all 200 copying examples (seed 0) in their original order, with split ids (the first 100 are discovery, the last 100 held-out), signatures from `copying_token_signature` with the model's own tokenizer, and `np.random.default_rng(seed)`. Each battery example (held-out indices 100-119) takes its partner from that result, so every partner is another held-out example with the same token layout.
- (b-resample) runs three times: seed 2 (main), then seeds 3 and 4. Each seed is a separate configuration, P1 applies to each, and the output reports, per seed, the number of examples used and dropped.
- On GPT-2 these are the paper's exact partners. On other models the signatures come from that model's tokenizer, so the partners follow the paper's procedure but can differ.

### T4 (replaces amendment 1, section 6, first two bullets)
- Let r be the stated replacement for the ablation type: zero, the discovery-split mean, or the resample partner's z^h. Let e = W_O^h (r - z^h_clean), the change in o that a correct ablation of that type would cause. T4 passes if max |o_abl - o_clean| >= 0.01 * max |e|, both maxima over the batch and all non-padded positions.
- (a) uses the zero-ablation e = -W_O^h z^h_clean, because that is what (a) should have done. So do (c), (d) and (e), which all claim to zero-ablate head h; (e) uses TransformerLens's `W_O[l, h]`.
- If max |e| < 1e-5 * max |o_clean| (the T3 tolerance), that (l, h) is recorded as "T4 below noise floor", counted in the output, and left out of the T4 pass and fail counts.
- The float64 rerun rule (amendment 1, section 6, third bullet) is unchanged.

### Where the Qwen runs happen
- All Qwen2.5-1.5B runs, including any float64 reruns, are done on Juli's machine (24 GB RAM), on CPU in float32 as specified (float64 for the reruns).

## Amendment 3 (2026-12-16, Nick, before any battery code was written or run; no results exist)

This replaces the parts of amendments 1 and 2 named below. Everything else stands.

### Noise floor (replaces amendment 2, T4 section, third bullet)
- An (l, h) is "below noise floor" when 0.01 * max |e| < 1e-5 * max |o_clean|, that is, when the T4 threshold itself is below the T3 tolerance. Such an (l, h) has no T4 result.

### A separate label for those heads (adds to amendment 1, section 3)
- "Below noise floor" is a label of its own, for every implementation. These (l, h) are counted and reported separately, with their T1-T3 results.
- They are left out of the whole-run label of (c). If every (l, h) in a run is below the noise floor, the run's label is "below noise floor".
- For the other implementations, only T4 is affected: their T1-T3 results still count towards pass or fail.

### Who runs what (replaces "Nick runs it" at the top)
- Nick runs every cell except the Qwen2.5-1.5B cells. Juli runs those on her machine (amendment 2).

### Pinned library versions
- Every cell runs with torch 2.8.0 and transformers 4.57.3.
- The script records the Python, torch and transformers versions in the output JSON at start-up, and stops before any forward pass if torch or transformers differs from these.
- This includes the separate environment for (e). If TransformerLens cannot be installed alongside these versions, (e) is reported as "not run" with that reason, under the original rule.
