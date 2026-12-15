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
