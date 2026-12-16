# Pre-specification N1: the pipeline on architectures outside the GPT-2 family

Written 2026-12-16, before any pipeline run on these models. Nick runs it (issue #2, N1). Reported regardless of outcome. Changes after this point go in a dated amendment at the bottom, written before results are seen.

## Question
Every causal result so far comes from GPT-2, DistilGPT2 and Qwen2.5-1.5B. Two of these are GPT-2 family, and Qwen2.5 shares its block layout with Llama.

Questions:
- (1) Do the RQ0, RQ1 and RQ2 findings hold on a GPT-NeoX model and on a small Llama-style grouped-query model?
  - RQ0: does the naive post-projection slice disagree with the pre-projection hook?
  - RQ1: is the off-target arithmetic task at floor?
  - RQ2: do the selected heads beat matched random-head controls on held-out data, and are they specific to copying?
- (2) Does mean ablation change the selected set as it did on GPT-2?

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
- Out of scope here: the Qwen2.5-1.5B repeat (N1's third model). It needs more than the 8 GB laptop and gets its own pre-spec once compute is arranged.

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
- Zero ablation (primary) and mean ablation (reference means from the copying discovery split, all non-padding positions), as in the submission.
- The naive post-projection slice is run only for the RQ0 comparison.

## Data
Same generators and seeds as the saved GPT-2 files.
- Copying (target): `get_induction_tasks`, seed 0, N = 200.
  - discovery = examples 0-99; held-out = examples 100-199.
  - Both tokenizers build the full 80-word single-token pool, and all 200 examples pass `is_valid_qa`.
- Arithmetic (off-target control): `get_arithmetic_control_tasks`, seed 1, N = 200, max operand 20.
  - Pythia tokenizes " 24" as one token, so the original format is kept.
  - SmolLM2 splits " 24" into a bare space plus one token per digit: `['Ġ', '2', '4']`. This is the Qwen problem that `run_qwen_arith_corrected_format.py` addressed.
  - For SmolLM2 the arithmetic task is therefore scored in both formats:
    - original (" 24"), for comparability;
    - corrected ("24", no leading space), primary for specificity.
  - Both are reported.

## Analyses (per model; the same code as `scripts/run_neurips_experiments.py`)
A. **RQ1 baselines.** Exact match and mean log-probability, each with a bootstrap 95% CI (2,000 resamples), on copying and on arithmetic (both formats for SmolLM2).
B. **RQ0.** Per-head discovery Delta under the naive slice and under the pre-projection hook, across all heads. Reported:
   - Pearson r and Spearman rho;
   - mean |difference|;
   - top-5 overlap.
C. **RQ2.**
   - Selection: top 5 by mean discovery Delta.
   - Held-out Delta against 1,000 random 5-head sets (seed 42) and 1,000 layer-matched sets (seed 43); p = (k+1)/1001.
   - Bootstrap CI on the candidates' held-out Delta.
   - Discovery-vs-held-out Spearman over all heads.
   - Specificity S = held-out copying Delta - arithmetic Delta, against random sets.
D. **Mean ablation.**
   - RQ2 repeated with mean ablation.
   - Zero-vs-mean Pearson and Spearman on discovery.
   - Top-5 overlap with the zero-selected set.

## Sanity checks (the run stops if any fails)
- Before loading either new model, the script recomputes GPT-2 zero ablation on copying (seed 0, N = 200). Every per-head held-out Delta must match `neurips/experiment_results/gpt2_results.json` -> `rq2_candidate_vs_controls.per_head_delta_heldout` to within 1e-4. There are no saved numbers for the new models, so this checks the shared code path.
- `tests/test_new_architectures.py` and the full suite pass on the commit that is run.
- For each new model, the unablated per-example log-probabilities are computed twice and must be identical. The baseline must also be the same under every ablation method (the pipeline's existing assert).

## Predictions
TODO (Nick): fill in and commit before any run on these models.

## What would change the conclusion
TODO (Nick): write together with the predictions.

## Open before freezing
- TODO (Nick): include resample ablation (`run_resample_copying.py`) for these models, or leave it to a later amendment?

## Output
- `revision/experiment_results/pythia-410m_new_architecture.json`
- `revision/experiment_results/smollm2-360m_new_architecture.json`

Each is opened with mode "x" and never overwritten. `neurips/experiment_results/` is only read.

## Code location
- `attention_modules()` in `src/ablation.py`: the GPT-NeoX branch is new; SmolLM2 uses the existing Llama/Qwen2 branch.
- Tests: `tests/test_new_architectures.py`.
- Run script (to be written): `scripts/run_new_architectures.py`.
  - It reuses the functions in `scripts/run_neurips_experiments.py` but writes its own output with mode "x".
  - `run()` in that file opens its output with mode "w" and defaults to `neurips/experiment_results/`, so it is not called directly.
- One model is loaded at a time (8 GB laptop, about 1.9 GB peak per model in the tests).
