# Which heads survive a change of examples?

On the 20 MMLU-Pro discovery questions, both Qwen3 models selected the same head in CPU replay as in the original experiment. After resampling those questions, head 14 won **57.05%** of draws on 1.7B and head 25 won **99.30%** on 8B. Ties split credit. These frequencies describe the observed items. They do not estimate how often each head would win on a different benchmark.

For each head, we replace its final-token output with zero before projection. We rank heads by the mean [KL divergence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html) from the intact ten-letter distribution to the altered distribution. We then hold the original head and fitted constant fixed on 50 disjoint evaluation items. Smaller KL means less change to the distribution.

| Model | Learned minus mean KL, nats | Learned minus zero KL, nats |
|---|---:|---:|
| 1.7B | −0.00124 [−0.00369, 0.00020] | −0.00340 [−0.00767, 0.00059] |
| 8B | −0.01904 [−0.04869, 0.00716] | +0.00447 [−0.00518, 0.01343] |

All four intervals include zero. We have limited precision for comparing replacements. The intervals condition on the fitted constant and the selected head. They omit training and selection uncertainty.

## Replay limits

The initial CPU implementation indexed the answer vocabulary twice. Its intact logits failed validation and we discarded the output. The corrected implementation indexes ten projection rows once, expands the final block's four-bit weights and uses CPU float32 matrix products with bfloat16 outputs. The maximum absolute deviation from cached intact logits was 0.25 for each model. The script stops above the original replay tolerance of 0.5. The full-sequence estimates in revision/qwen_transfer remain primary. The learned-minus-mean point estimate even changes sign on 1.7B. These CPU intervals apply only to this replay.

Separately, the 20 saved copying splits in neurips/experiment_results produced identical five-head sets for 171 of 190 split pairs on GPT-2 and all 190 on DistilGPT2. The splits reuse examples. Pair counts are descriptive. They cannot be compared directly with the single-head MMLU-Pro frequencies.

Use the cache prepared as in revision/qwen_transfer/README.md with MLX 0.33.0 and mlx-lm 0.32.2. Set CACHE to a folder containing states.npz, fitted.npz and qwen8q, with the smaller model's corresponding files and qwen17q inside small/. The model caches remain local. The tests can check saved results without loading the models.

## Reproduction

This exploratory audit used 641f616 on December 19, 2026. Run the following in robustness_dec19 with Python 3.12 and NumPy 2.5.5.

```sh
python -m unittest -q
HF_HUB_OFFLINE=1 python audit.py "$CACHE" > /tmp/InterpretabilityNLPProject_replay.json
cmp results.json /tmp/InterpretabilityNLPProject_replay.json
```

The [percentile intervals](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) use 20,000 draws with seed 20261219 and endpoints at the 2.5th and 97.5th percentiles. Each interval covers a single contrast. We make no family-wide significance claim. The full numbers are in [results.json](results.json).
