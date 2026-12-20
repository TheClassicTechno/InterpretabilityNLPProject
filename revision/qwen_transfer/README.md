# Last-position transfer check

Use separate working directories for each model. We used Apple silicon, MLX 0.33.0, mlx-lm 0.32.2 and 4-bit conversion with the default group size. Save the [validation parquet](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/validation-00000-of-00001.parquet) as val.parquet. Run prepare.py with PyArrow. Set S to this script folder and MODEL to a local Qwen3-8B (b968826d9c46dd6066d109eabc6255188de91218) or Qwen3-1.7B (70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) snapshot.

    python -m mlx_lm.convert --hf-path "$MODEL" --mlx-path q -q --q-bits 4
    python "$S/prepare.py"
    python "$S/capture.py" q
    python "$S/intervention.py" q > replay.json
    python "$S/native_check.py" q > native.json
    python "$S/mediation.py" q > mediation.json

Use native.json for the held-out estimates. The cached replay uses different matrix shapes and produced a maximum logit discrepancy of 0.25 on both models. The full-sequence verification requires exact equality of the ten original answer logits for every held-out item. The intervention changes only the last token. The model must pick a letter without generating an explanation. Predictions can depend on letter preference. The validation split is small and does not support a benchmark leaderboard claim.

For the downstream check, the source is the penultimate layer head at the same index as the highest-ranked final head. This is a fixed probe with no assumption of a shared function across layers. Compare the lesioned answer against a run that restores one final-layer head to its clean value. Select the highest mean benefit of allowing that head to respond on 20 discovery items. Report the other 50, including failures of the intact model. The interval resamples items and holds discovery fixed.
