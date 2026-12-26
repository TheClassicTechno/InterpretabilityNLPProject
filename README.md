# When Do Attention-Head Ablations Support Causal Claims?

**Projection-Level Confounds, Floor Effects, and Matched Controls**
Juli Huang (Stanford University). *Interpretability as a Science* workshop, NeurIPS 2026.

[arXiv:2610.00373](https://arxiv.org/abs/2610.00373) · [Paper (PDF)](neurips/neurips_2026.pdf) · [Poster (PDF)](neurips/poster/poster.pdf) ·
[Claim → evidence map](neurips/claim_evidence_map.md) ·
[Reproducibility provenance](neurips/experiment_results/reproducibility_provenance.md)

**December 26 revision** · [Updated manuscript](icmlpaper/main.pdf) · [Experimental findings](march/findings.md) · [Replication instructions](march/README.md) · [Research plan](marchplan.txt)

In a separate study, replacing five heads' outputs with their clean values recovered 99.7% of the average IOI score gap and 90.7% on Greater-Than. The downstream response to zeroing GPT-2 head 9.6 improved performance, but the score also improved when we held the proposed backup heads fixed. The revision distinguishes this response from repair of damage.

Does zeroing a slice of a transformer’s attention output isolate one head? Across GPT-2 small, DistilGPT2 and Qwen2.5-1.5B-Instruct, the target head’s median signed share of the contribution removed at the scored position was only **5–6%**. Even with the intervention placed before projection, the choice of replacement changed which heads appeared important.

[Workshop findings](#findings) · [December 2026 experiments](#revision-experiments-dec-2026) · [Quickstart](#quickstart) · [Project history](#project-history)

![Main figure: accuracy vs. log-probability, candidate heads vs. matched controls, and task specificity](neurips/figures/main_figure.png)

## News

- **Dec 2026:** revision experiments for the next version of the paper (see
  [Revision experiments](#revision-experiments-dec-2026)): an exact decomposition of what the naive hook
  removes, variable-length copying, and position-conditioned mean ablation. Each was pre-specified in
  `revision/prespec/` before any code was run, and every pre-registered prediction held.
- **Nov 2026:** response-period analyses: specificity at equal sample sizes (GPT-2, DistilGPT2) and
  Qwen2.5 arithmetic scored in the corrected answer format (`scripts/run_equal_n_specificity.py`,
  `scripts/run_qwen_arith_corrected_format.py`).
- **Nov 2026:** workshop poster (61 × 85 cm) added in `neurips/poster/`.
- **Oct–Nov 2026:** camera-ready version. Added mean and resample ablation, the Qwen2.5 replication,
  IOI, partition sensitivity, a format-matched control and exact floor intervals. Every number in
  the paper is checked against saved results by `scripts/verify_paper_numbers.py`.

## Findings

Tasks: a controlled induction-style copying task, an off-target arithmetic control, and a
format-matched sequence-continuation control.

| # | Finding | Key evidence (GPT-2 small) |
| :-- | :--- | :--- |
| 1 | **A naive head-ablation hook doesn't ablate a head.** A forward hook on the attention module's output zeroes a channel slice *after* the output projection has mixed every head together. | Corrected (pre-projection) vs. naive per-head effects: Pearson r = 0.057, 0 of the top-5 heads shared |
| 2 | **Binary accuracy hides effects at a floor and near a ceiling.** Log-probability of the gold continuation stays graded, and every causal claim below uses it. | Arithmetic 0.0% (floor), copying 99.5% (near ceiling) |
| 3 | **Five heads show an effect that replicates on held-out data, but task specificity is not robust.** | Ranking stable across splits (Spearman ρ = 0.974, 144 heads). Top-5 held-out effect 0.412 nats beats 1,000-draw random and layer-matched controls (Monte Carlo p = 0.001 each), in the original split and in all 20 re-partitions. Specificity vs. arithmetic inconclusive (p = 0.078; p = 0.274 at N = 500); vs. the format-matched control it disappears (p = 0.567) |
| 4 | **The replacement value changes which heads are selected.** | Under mean ablation the zero-selected heads keep 0.005 vs. 0.412 nats (post hoc), and reselection yields a disjoint set that still beats both controls. Under resample ablation (pre-specified) they keep 0.020 nats (p = 0.346 vs. random). On IOI, zero ablation shares only 2 of its top-5 heads with mean or resample ablation |

**Replications.** On DistilGPT2 the intervention-semantics and matched-control findings replicate
and the arithmetic floor recurs. Copying accuracy is lower there (90.0%), so GPT-2's near-ceiling
example does not replicate. Qwen2.5-1.5B-Instruct, a different architecture family, reproduces the
projection confound (r = 0.108, 0/5 overlap) and the matched-control separation under both
baselines.

## Revision experiments (Dec 2026)

These results come after the workshop paper and are not in it. Designs and predictions are in
`revision/prespec/` (J2, J3, J5), committed before each run; results are in
`revision/experiment_results/`.

| | Question | Result |
| :-- | :--- | :--- |
| **J5** | What does the naive hook actually remove? The attention output is a sum of one term per head plus a bias, so the slice it zeroes can be split exactly into each head's share. | At the scored position, the named head's own share of what is removed has a median of **0.050** (GPT-2), **0.059** (DistilGPT2) and **0.061** (Qwen2.5-1.5B). Other heads account for about 93–95%. The output-projection weights explain why: the share belonging to the named head is 0.077, 0.076 and 0.080, close to the 1/12 expected from unstructured mixing. |
| **J2** | Are the selected copying heads just reading a fixed position? The copy distance is varied from 3 to 6 tokens. | No. On held-out prompts the five originally selected GPT-2 heads cost **0.441** nats (random 5-head sets: 95th percentile 0.125; p = 0.001 vs. random and layer-matched sets), and the effect holds at every distance (Holm-corrected p = 0.004 for each). Re-selecting heads picks 4 of the same 5 in GPT-2 and all 5 in DistilGPT2. Individual heads differ by distance, and the set's effect is smaller at distance 6 (0.233 nats). |
| **J3** | What happens with a replacement value that respects position (the head's mean output at each position)? | The five zero-ablation heads have no measurable effect: **−0.004** nats (95% CI −0.009 to 0.002; p = 0.862 vs. random sets), compared with 0.412 under zero ablation. Selecting heads under this replacement picks five layer-10/11 heads, the same five that resample ablation picks (0.155 nats, p = 0.001). Per-head effects correlate with resample at r = 0.965 and with zero ablation at r = 0.248. This is consistent with the early-layer zero-ablation effect coming from pushing heads off their normal output range, but does not prove it. |

```bash
python scripts/run_naive_hook_decomposition.py --model gpt2 --output /tmp/j5_gpt2.json
python scripts/run_variable_length_copying.py --model gpt2 --output /tmp/j2_gpt2.json
python scripts/run_position_mean_ablation.py --output /tmp/j3_gpt2.json
```

## Quickstart

The reported runs used Python 3.9.6, PyTorch 2.8.0, transformers 4.57.3, NumPy 2.0.2 and
Matplotlib 3.9.4, pinned in `requirements.txt`.

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -r requirements.txt

python -m unittest discover -s tests -v     # 41 tests, a few seconds, no model download
python scripts/verify_paper_numbers.py      # check every number in the paper against saved results
```

The tests check that the corrected pre-hook zeroes exactly one head's slice of the output-projection
input and nothing else. They also check that removing the hook restores the output, that the naive
hook changes logits while leaving that input untouched, and that the resample hook replaces only the
target slice. Finally, they check the layer-matched controls, the Monte Carlo correction, the IOI
prompts, the sequence-continuation control and the exact binomial intervals.

The experiments run on CPU or CUDA; the reported measurements used one 10-core Apple M5 CPU with
24 GB of memory and no GPU. No weights or datasets are stored here. Models download from Hugging
Face on first use, and every task is generated in memory by `src/dataset.py` from the seeds
recorded in each result file. Exact model revisions and weight hashes are in the provenance file.

## Reproducing the paper

Primary GPT-2 run (199 s on the machine above):

```bash
python scripts/run_neurips_experiments.py --model gpt2 \
  --output neurips/experiment_results/reproduced_gpt2_results.json \
  --n-induction 200 --n-arithmetic 200 --arithmetic-max-operand 20
```

<details>
<summary><b>DistilGPT2 replication and the N = 500 GPT-2 check</b></summary>

```bash
# DistilGPT2 (58 s)
python scripts/run_neurips_experiments.py --model distilgpt2 \
  --output neurips/experiment_results/reproduced_distilgpt2_results.json \
  --n-induction 200 --n-arithmetic 200 --arithmetic-max-operand 20

# GPT-2 at N = 500 (429 s), reported even though its specificity statistic is weaker
python scripts/run_neurips_experiments.py --model gpt2 \
  --output neurips/experiment_results/reproduced_gpt2_n500_results.json \
  --n-induction 500 --n-arithmetic 500 --arithmetic-max-operand 30
```

</details>

<details>
<summary><b>Camera-ready analyses (mean/resample ablation, Qwen2.5, IOI, robustness, floor intervals)</b></summary>

Each script writes a new file and refuses to overwrite an existing one, so pass `--output` (or
`--out-dir`). Measured times and memory are in the provenance file.

```bash
# Mean-ablation robustness (Sec. 4.4, Table 2)
python scripts/run_neurips_experiments.py --model gpt2 --ablation mean \
  --output neurips/experiment_results/reproduced_gpt2_meanablation_results.json
python scripts/run_neurips_experiments.py --model distilgpt2 --ablation mean \
  --output neurips/experiment_results/reproduced_distilgpt2_meanablation_results.json
python scripts/posthoc_mean_vs_zero.py            # post hoc, reads saved per-head vectors

# Qwen2.5-1.5B-Instruct (App. C; ~3.3 CPU-hours, 9.0 GiB) and arithmetic-format check (Sec. 4.2)
python scripts/run_neurips_experiments.py --model Qwen/Qwen2.5-1.5B-Instruct --ablation mean \
  --output neurips/experiment_results/reproduced_qwen2.5-1.5b-instruct_meanablation_results.json
python scripts/diagnose_arithmetic_format.py \
  --output neurips/experiment_results/reproduced_arithmetic_format_diagnostic.json

# IOI under zero, mean and resample ablation (Sec. 4.5, App. D)
python scripts/run_ioi_ablation_methods.py --model gpt2 --out-dir /tmp/ioi_rerun

# Partition sensitivity (C1) and format-matched control (C2), pre-specified in
# neurips/camera_ready_design.md (Sec. 4.3, App. E)
python scripts/run_camera_ready_robustness.py --model gpt2 \
  --output neurips/experiment_results/reproduced_gpt2_camera_ready_robustness.json
python scripts/run_camera_ready_robustness.py --model distilgpt2 \
  --output neurips/experiment_results/reproduced_distilgpt2_camera_ready_robustness.json

# Resample ablation on copying (C3), pre-specified (Sec. 4.4; ~15 min GPT-2, ~5 min DistilGPT2)
python scripts/run_resample_copying.py --model gpt2 \
  --output neurips/experiment_results/reproduced_gpt2_resample_copying.json
python scripts/run_resample_copying.py --model distilgpt2 \
  --output neurips/experiment_results/reproduced_distilgpt2_resample_copying.json

# Exact binomial intervals for the 0/200 arithmetic floors (post hoc, no forward passes)
python scripts/binomial_floor_intervals.py \
  --output neurips/experiment_results/reproduced_binomial_floor_intervals.json
```

</details>

<details>
<summary><b>Compare a rerun with the saved reference</b></summary>

The saved references are `gpt2_results.json`, `distilgpt2_results.json` and `gpt2_n500_results.json`
in `neurips/experiment_results/`, each with an independent `verification_*.json` rerun. Seeds and
resampling counts are fixed in the script and written to the output. Ignoring only the timestamp and
Git state:

```bash
jq -S 'del(.config.timestamp_utc, .config.git_commit)' \
  neurips/experiment_results/gpt2_results.json > /tmp/reference.json
jq -S 'del(.config.timestamp_utc, .config.git_commit)' \
  neurips/experiment_results/reproduced_gpt2_results.json > /tmp/reproduced.json
diff -u /tmp/reference.json /tmp/reproduced.json
```

The experiment is deterministic for the recorded software, model revision and seeds. The
`config.git_commit` in the saved results (`e2528cd`) predates the commit of the experiment code; the
provenance file gives the SHA-256 of the exact code that produced them.

</details>

**Figures.** `python scripts/make_figures.py` reads `neurips/experiment_results/gpt2_results.json`
and writes `neurips/figures/main_figure.png` and `rq0_naive_vs_correct.png`.
`scripts/make_poster_figures.py` builds the poster figures.

## Repository map

```
src/
  ablation.py                 ValidatedHeadAblator (corrected pre-projection ablation: zero, mean, resample)
                              + the naive post-projection hook, kept only for the RQ0 comparison
  dataset.py, metrics.py,     task generation, teacher-forced exact match and log-probability,
  controls.py                 bootstrap intervals, matched controls, Monte Carlo p-values
  position_mean.py            position-conditioned mean ablation (revision J3)
  revision_tasks.py           variable-length copying prompts (revision J2)
  legacy_invalid_ablation.py  the original, invalid HeadAblator (history only)
scripts/                      experiment pipeline, number verification, paper and poster figures
tests/                        intervention-semantics and control checks (41 tests)
neurips/
  neurips_2026.tex/.pdf       camera-ready paper; checklist.tex, reviewer_responses.md
  experiment_results/         saved results, verification reruns, provenance record
  figures/, poster/           paper figures and the workshop poster
  claim_evidence_map.md       every quantitative claim → the JSON field it comes from
  camera_ready_design.md      pre-specified camera-ready analyses
revision/
  prespec/                    pre-specified designs and predictions, committed before each run
  experiment_results/         revision result files
results/                      pre-audit exploratory runs (provenance only, not evidence)
run_experiments.py, config.py, inspect_results.py, quick_test.py,
src/{experiment,experiment_lite,baseline,analysis,visualization}.py   original exploratory pipeline
```

## Project history

The project originally concluded, from GPT-2 scoring 0% on arithmetic and GSM8K, that "no single
head is responsible" for reasoning and that this was "not a size issue." Both claims were
unsupported: with baseline accuracy already at 0%, an ablation cannot make it worse, so a null result
there is a floor effect, not evidence that no head matters. Auditing the ablation code also showed
the original hook was ablating the wrong thing (Finding 1). The current `src/` code and
`scripts/run_neurips_experiments.py` replace that analysis. The original 4–8-example task sets and
substring-match accuracy (`SimpleDataset` in `src/dataset.py`, `get_model_accuracy` in
`src/baseline.py`) are kept for reference only and support no claim in the paper.

## Citation

```bibtex
@inproceedings{huang2026headablations,
  title     = {When Do Attention-Head Ablations Support Causal Claims? Projection-Level Confounds, Floor Effects, and Matched Controls},
  author    = {Huang, Juli},
  booktitle = {Interpretability as a Science Workshop at NeurIPS},
  year      = {2026}
}
```

## Third-party assets

GPT-2 is under the MIT License; DistilGPT2 and Qwen2.5-1.5B-Instruct are under Apache 2.0. Hugging
Face `transformers` is used under Apache 2.0.
