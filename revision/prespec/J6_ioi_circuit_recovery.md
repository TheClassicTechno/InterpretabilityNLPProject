# Pre-specification J6: does each ablation method recover the known IOI circuit?

Written 2026-12-17, before any code for this analysis existed or was run.
Reported regardless of outcome.

## Question
The methods we compare disagree on which heads matter. Disagreement alone does not say which method is right. On indirect object identification (IOI) in GPT-2 small there is a published circuit (Wang et al., 2023, arXiv 2211.00593). We ask how well each method ranks those circuit heads above the other heads:

- naive post-projection zeroing (the invalid intervention);
- correct pre-projection zero ablation;
- correct pre-projection mean ablation;
- correct pre-projection resample ablation.

## Ground truth (checked against Figure 2 of arXiv 2211.00593 on 2026-12-17)
Layer.head, by the paper's classes:
- Name Mover: 9.9, 9.6, 10.0
- Negative Name Mover: 10.7, 11.10
- S-Inhibition: 7.3, 7.9, 8.6, 8.10
- Induction: 5.5, 6.9 and, in parentheses in the figure, 5.8, 5.9
- Duplicate Token: 0.1, 3.0 and, in parentheses, 0.10
- Previous Token: 2.2, 4.11
- Backup Name Mover: 9.0, 9.7, 10.1, 10.2, 10.6, 10.10, 11.2, 11.9

Sets:
- **Primary: all 26 heads** in Figure 2, including the three shown in parentheses.
- Sensitivity A: the 23 heads shown without parentheses.
- Sensitivity B ("core", 9 heads): Name Mover, Negative Name Mover and S-Inhibition heads.

The existing script `scripts/run_ioi_ablation_methods.py` lists only the 9 core heads. This analysis uses the full list above.

## Data and interventions
Everything is as in the saved run `results/naacl_ioi/gpt2_ioi_ablation_methods.json`:
- GPT-2 small, CPU, float32, the repo `.venv` (torch 2.8.0, transformers 4.57.3);
- N = 200 IOI prompts (data seed 0), split 100/100 (split seed 1);
- resample sources drawn with seed 2, in the same order as that script;
- mean reference from discovery-split clean prompts over all non-padding positions;
- metric: logit(IO) − logit(S) at the final prompt position; per-head effect = clean − ablated, per prompt.

The naive intervention is `_naive_post_projection_hook` in `src/ablation.py`: a forward hook on the attention block that zeroes channels [h·64, (h+1)·64) of its output, after `c_proj`.

## Statistics
- **Score per head:** absolute value of the mean effect over all 200 prompts. The circuit includes heads that lower the logit difference (Negative Name Movers), so sign is not used for ranking.
- **Primary metric: AUC.**
  - It is the probability that a random circuit head scores above a random non-circuit head (Mann–Whitney; ties count 1/2).
  - With the primary set this is 26 circuit heads against 118 others.
- **Also reported:**
  - precision at k = |circuit|;
  - the number of circuit heads among each method's top 5 and top 10.
- **Layer-stratified AUC (key secondary):** the same probability, using only pairs of heads in the same layer.
  - Only layers that contain both circuit and non-circuit heads count.
  - Each pair has equal weight.
  - This removes credit a method could earn just by flagging the right layers.
- **Uncertainty:**
  - 2,000 bootstrap resamples over prompts (seed 11), recomputing every head's mean effect, giving percentile 95% CIs;
  - paired CIs for AUC(method) − AUC(naive), from the same resamples.
- All three ground-truth sets are reported for every method.

## Sanity checks (the run stops if any fails)
- For zero, mean and resample ablation, the recomputed per-head mean effects over all 200 prompts match `per_head_mean_effect` in the saved file within 1e-4.
- The clean mean logit difference per split matches the saved baseline within 1e-4.
- Unit test of the AUC helpers on hand-computed toy cases, before the run.

## Predictions (fixed now)
- **P1:** each correct method (zero, mean, resample) has a higher primary AUC than the naive hook, and the paired 95% CI excludes 0.
- **P2:**
  - The naive hook's layer-stratified AUC has a 95% CI that includes 0.5. Within a layer, it does not separate circuit heads from the others.
  - Each correct method's layer-stratified AUC has a lower CI bound above 0.5.
- **P3 (weaker, exploratory direction):** mean and resample ablation have a higher primary AUC than zero ablation. Wang et al. used mean ablation and path patching, and the saved zero top 5 contains two non-circuit layer-0/1 heads.

## What would change the conclusion
- If the naive AUC equals or exceeds the correct zero-ablation AUC (paired CI includes 0 or is positive), the naive hook recovers the IOI circuit about as well as the correct one. The paper would then report that the projection error does not hurt circuit recovery on IOI, and would rest its case on the decomposition (J5) alone.
- If the correct methods' layer-stratified AUC CI includes 0.5, single-head ablation recovers only the circuit's layers, not its heads. The paper would then say so.

## Caveats to state in the paper
- **Not neutral ground truth.** Wang et al. found the circuit with path patching and mean ablation, so agreement with them favors those choices.
- **Backup Name Movers are hard to find.** They take over only when the main Name Movers are knocked out, so single-head ablation is not expected to find them. This lowers every method's AUC, and Sensitivity B shows how much.
- **Prompt set.** Our prompts follow Wang et al.'s templates but are not their exact dataset.

## Output
- `revision/experiment_results/gpt2_ioi_circuit_recovery.json` (mode "x"), with per-prompt-mean effects for all four methods and the config.
- Log: `revision/logs/J6_gpt2.log`.
