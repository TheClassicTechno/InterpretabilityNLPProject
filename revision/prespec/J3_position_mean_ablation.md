# Pre-specification J3: position-conditioned mean ablation

Written 2026-12-13, before any code for this analysis existed or was run.
Requested in review of an earlier version. Reported regardless of outcome.

## Question
The current mean ablation replaces a head's output with one mean taken over all non-padding positions. That value may not occur at any real position.

A position-conditioned mean replaces the output at position t with the head's mean output at position t. This is closer to what the head normally writes at that position.

This is a DIFFERENT intervention from mean ablation, and the paper will say so. It keeps whatever the head contributes on average at each position and removes only example-specific information.

Questions:
- (1) Do the zero-selected heads keep their effect under it?
- (2) Which heads does it select?
- (3) How do those heads overlap with the zero-, mean- and resample-selected sets?

## Design
- Model: GPT-2 small, CPU.
- Data: the copying task (seed 0, N = 200).
  - Every example has the same token length (all words are single tokens), so the position index is well defined.
  - Discovery = examples 0-99; held-out = examples 100-199, as in the saved files.
- Reference means:
  - for each layer, each head and each position t, the mean of the head's slice of the c_proj input over the 100 discovery examples;
  - the same split as the existing mean ablation.
- Intervention:
  - a forward pre-hook on c_proj that overwrites head h's slice at every position t with the reference mean for t;
  - it is applied at every position, including the answer-token position (which does not affect the scored logit).
- Selection: top 5 by mean discovery Delta. Held-out Delta against 1,000 random sets (seed 42) and 1,000 layer-matched sets (seed 43); p = (k+1)/1001.
- Also reported:
  - the held-out Delta of the saved zero-selected heads under this intervention, with a bootstrap CI, against both controls;
  - the top-5 overlap with the zero-selected, mean-selected and resample-selected sets (resample: `gpt2_resample_copying.json`, primary source seed);
  - Spearman and Pearson correlations of all 144 per-head held-out effects with the zero, mean and resample effects.
- No specificity analysis: the control tasks have other lengths, so per-position means are not defined for them.

## Sanity checks (the run stops if either fails)
- Recomputed zero-ablation held-out per-head Delta matches `gpt2_results.json` within 1e-4.
- Unit test: with position-conditioned means computed from a single example and applied to that same example, the output is unchanged (to within 1e-5).

## Predictions (fixed now)
- P1: the zero-selected heads' held-out Delta falls well below their zero-ablation value (0.412). Because the positional mean keeps their average contribution, it should be close to the resample value (0.020) and not exceed the random-set 95th percentile.
- P2: the position-mean top 5 overlaps the resample top 5 by at least 2 heads, and overlaps the zero-selected top 5 by at most 1.

## What would change the conclusion
- If the zero-selected heads keep a large effect (p <= 0.05 against both controls), the replacement-value dependence on GPT-2 is narrower than the paper says. The paper would then state that position-aware replacement agrees with zero ablation.

## Output
`revision/experiment_results/gpt2_position_mean_ablation.json` (mode "x").

## Amendment 1 (2026-12-13, before any run; found by a unit test)
The premise "every example has the same token length" is false. GPT-2 copying prompts plus answer are 9, 10 or 11 tokens long:
- discovery: 70 / 29 / 1;
- held-out: 68 / 32 / 0.

The length is set entirely by whether the first word splits into two tokens, so all examples of one length share the same token layout.

Changed design (fixed before any run):
- Reference means are computed separately for each token-length group, from the discovery examples of that group.
- Each example is ablated with the means of its own group. Within a group, position t has the same role in every example, which makes this the role-conditioned mean a reviewer suggested.
- Groups with fewer than 10 discovery examples are excluded from selection and evaluation. This excludes length 11 (1 discovery example), whose "mean" would be that example's own activation.
- Discovery N is therefore 99; held-out N is 100. Both are reported.
- The same exclusion applies to the zero-ablation comparison numbers recomputed in this script. The saved full-N zero values are also reported, for reference.

Analyses, predictions and falsifier are otherwise unchanged.
