# March experiment replication

Run from the project root. The scripts write to march/runs and replace
outputs with the same name. Use a separate copy to retain a previous run.
The existing December paper and results are inputs only.

The local GPT-2 environment uses Python 3.9, PyTorch 2.8.0, Transformers
4.57.3, NumPy 2.0.2 and Matplotlib. Cache the Hugging Face gpt2 model at
revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. See data.py for its path.
The MLX environment and quantization instructions are in
[the Qwen transfer notes](../revision/qwen_transfer/README.md).
QWEN_CACHE points to a directory with mlxenv/bin/python, small/qwen17q
and qwen8q. Neither model weights nor virtual environments are bundled.

## Recreate

```sh
export HF_HUB_OFFLINE=1
mkdir -p march/runs
.venv/bin/python -m march.data
.venv/bin/python -m march.pilot
for task in ioi gt; do
  .venv/bin/python -m march.screen "$task" || exit 1
  .venv/bin/python -m march.evaluate "$task" || exit 1
done
bash march/continue.sh
.venv/bin/python -m unittest march.test_design
```

The protocol snapshot predates held-out scoring. Its first checksum refers
to the then-current marchplan.txt, preserved as march/protocol.txt. To check
the snapshot after the plan has been updated, run

```sh
sed 's/  marchplan.txt/  march\/protocol.txt/' march/protocol.sha256 | shasum -a 256 -c -
```

## Audit without weights

```sh
.venv/bin/python -m march.report
.venv/bin/python -m march.extended_report
.venv/bin/python -m unittest march.test_design
```

* ioi.json and gt.json are split manifests. Array index within each split
  identifies the experimental unit. Template IDs refer to src/dataset.py
  for IOI. GT template values identify duration nouns.
* *_selection.json stores all discovery effects and the frozen choices.
  Heads are zero-indexed layer.head pairs. A head index of -1 denotes
  the entire MLP output. Selection and evaluation use different rows.
* *_test.json stores raw scores in test order. The donor array indexes that
  same split. Each random_i column is the score under the lesion with a
  matched set frozen. Subtract it from free for the response of that set.
* *_summary.json contains point estimates and paired percentile intervals
  in the order [mean, lower, upper]. fraction is a ratio of means. Each
  top5_frequency is a selection frequency over 1,000 discovery bootstraps.
* *_verified.json contains maximum absolute differences against full passes
  on every twentieth held-out example. pilot.json also checks all vocabulary
  logits with full forwards. *_generalization.json uses a separate 100-case
  set, so keep its results separate.
* *_alt_*.json stores vector fits and edited minus baseline scores.
  Full-vocabulary KL is in nats. Flips are indicators of a positive IOI
  margin becoming nonpositive. Reverse edits here use edited minus clean,
  the opposite sign to damage in the main summary. The k prefix denotes the
  main corruption, alt the second corruption, neutral a control change.
* qwen_*.json uses a layer offset because the runner caches the first blocks.
  extensions.json translates those indices to absolute layer numbers. The
  source and later head are selected independently for each model.
* scale.json is an exploratory check with the final LayerNorm denominator
  held at its clean value. Its power estimate uses pilot residual resampling
  and a normal critical value. It does not enter the primary test.
