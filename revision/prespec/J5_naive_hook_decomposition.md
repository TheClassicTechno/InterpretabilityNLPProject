# Pre-specification J5: what the naive post-projection hook actually removes

Written 2026-12-13, before any code for this analysis existed or was run.
Reported regardless of outcome.

## Question
The naive hook for "head h" in layer l zeroes channels S_h (the h-th head-sized block) of the attention block's output, o = sum_j W_O^j z^j + b. The removed vector is

    r = [o]_{S_h} = sum_j [W_O^j z^j]_{S_h} + [b]_{S_h}

That is, it is made of one term per head j plus the bias. We measure how much of r comes from head h itself. This is an exact decomposition of what the intervention does, so it needs no statistical test.

## Quantities (for every layer l and head index h)
1. Signed share of source s, where s is any head j or the bias:
   - share_s = <c_s, r> / ||r||^2, with c_s the source's term restricted to S_h.
   - The shares add up to exactly 1 at every position (checked numerically).
   - Reported for s = h (self), s = bias, and the sum over j != h (other heads).
2. Squared-norm share of head h:
   - ||c_h||^2 / (sum_j ||c_j||^2 + ||[b]_{S_h}||^2).
   - Secondary, because it ignores cancellation between terms.
3. Weight-only block ratio:
   - The fraction of the squared Frobenius norm of W_O's output columns S_h that comes from head h's input rows: ||W_O[h rows, S_h cols]||_F^2 / ||W_O[:, S_h cols]||_F^2.
   - Value under a W_O with random orientation: 1/H.
   - It equals 1 only if W_O is block-diagonal on this channel partition. That is the only case in which the naive and correct hooks remove the same thing.

Quantities 1-2 are averaged over positions in two ways, both reported:
- (a) every non-padding position;
- (b) only the position whose logits score the answer (the last prompt token).

## Data and models
- Data: the copying task (seed 0, N = 200), the same examples as the saved files.
- Models, all on CPU:
  - GPT-2 small: c_proj is Conv1D, so W has shape [in, out] and o = z W + b;
  - DistilGPT2: the same layout;
  - Qwen2.5-1.5B-Instruct: o_proj is Linear with no bias, so W has shape [out, in] and o = W z. Its slice width is hidden/num_heads = 128, the same width the naive hook uses.

## Sanity checks (the run stops if any fails)
- For every layer, the sum of the per-source terms reproduces the module's actual output (captured by a hook) to within 1e-4 (max abs).
- The signed shares add up to 1 to within 1e-4, on positions where ||r|| > 1e-6.

## Predictions (fixed now)
- P1: in every model, the median signed self-share over the (l, h) pairs at the scored position is below 0.25. The naive hook therefore mostly removes other heads and the bias.
- P2: the weight-only block ratio is close to 1/H: the median over (l, h) lies within a factor of 2 of 1/H.

## What would change the conclusion
- If the median self-share is above 0.5, the naive hook mostly removes head h. The near-zero correlation with correct ablation would then need another explanation (for example, removing only some of the head's channels), and the paper would say so.

## Output
`revision/experiment_results/<model>_naive_hook_decomposition.json` (mode "x").
