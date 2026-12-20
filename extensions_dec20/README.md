# Refitting a constant after selecting a head

Use the local caches from revision/qwen_transfer as described in robustness_dec19. Run from this directory with MLX 0.33.0 and mlx-lm 0.32.2. CACHE contains states.npz, fitted.npz and qwen8q, with the smaller model under small/. Only the original order comes from fitted.npz.

    python refit.py "$CACHE"
    python refit.py "$CACHE" --fixed
    python refit.py "$CACHE" --split
    python report.py > results.json
    python -m unittest -v

Each draw starts from the discovery mean and fits a constant with 40 Adam updates at 0.02. Selection uses zero-ablation KL on discovery items. The fixed arm holds the original head identity constant while refitting on the same draws. The split arm randomly repartitions all 70 cached examples ten times. Each partition uses only its 20 discovery rows for ranking and fitting. The other 50 rows supply the scores.

In results.json, better counts strict improvements over the indicated baseline. Mean, low and high refer to learned minus baseline KL in nats. These ranges describe repeated fits on overlapping questions. Native full-sequence results remain primary. More questions and independently sampled tasks are needed for generalization.
