#!/bin/bash
set -eu
export HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore
py=.venv/bin/python
for task in ioi gt; do
  "$py" -m march.verify "$task"
done
"$py" -m march.report
for task in ioi gt; do
  "$py" -u -m march.alternatives "$task"
done
"$py" -m march.generalize
"$py" -m march.scale
base=${QWEN_CACHE:-../dec18-local-only}
"$base/mlxenv/bin/python" -u -m march.qwen "$base/small/qwen17q" 1.7b
"$base/mlxenv/bin/python" -u -m march.qwen "$base/qwen8q" 8b
"$py" -m march.extended_report
