# Native verification and subject transfer

Run from this directory with Python 3.12 and NumPy. The two native JSON files store per-question KL in nats for each fitted intervention. The first three blocks of ten use fixed heads, reselected heads and new splits. The last row covers a new subject holdout. A win means strictly lower average divergence from intact answer probabilities.

    python report.py > replay.json
    cmp result.json replay.json
    python -m unittest

To regenerate, use the MLX environment and trusted local CACHE described in ../extensions_dec20, plus PyArrow for selection. CACHE includes the validation parquet as val.parquet and questions.json. Put the [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/tree/b189ec765aa7ed75c8acfea42df31fdae71f97be) test parquet in a separate writable WORK directory as test.parquet. Run in order. Wait for recreate.py to finish before native scoring.

    python select_items.py "$CACHE/val.parquet" "$WORK/test.parquet" "$WORK/items.json"
    python recreate.py "$CACHE" "$WORK"
    python native.py "$CACHE" "$WORK" 1.7b
    python native.py "$CACHE" "$WORK" 8b

Selection and constant fitting still use CPU replay. Native verification evaluates these frozen choices with full sequence length and the quantized model. Reuse of upstream activations is exact for these last-block edits. The ten answer logits for intact prompts must match cache values on validation and unmodified forward passes on fresh items. Distinct subjects here mean subjects withheld from the new discovery step. Pretraining overlap is unknown.

See [Optimal ablation](https://arxiv.org/abs/2409.09951), [MMLU-Pro](https://arxiv.org/abs/2406.01574) and [localization versus editing](https://arxiv.org/abs/2301.04213).
