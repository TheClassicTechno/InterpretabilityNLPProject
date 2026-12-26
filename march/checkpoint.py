"""Human-readable summaries of the raw intervention arrays."""

import sys
from .report import runs, stats, load
import numpy as np


def table(path):
    d = {k: np.array(v) for k, v in load(path.stem)["rows"].items()}
    print(path.stem)
    for key in [
        "zero_kl",
        "mean_kl",
        "resample_kl",
        "k_full",
        "k_dir",
        "k_complement",
        "k_shuffled",
        "alt_dir",
        "neutral_dir",
    ]:
        print(key, stats(d[key]))
    print(
        "learned minus mean",
        stats(np.mean([d[f"fit{i}_kl"] for i in (11, 22, 33)], axis=0) - d["mean_kl"]),
    )


if __name__ == "__main__":
    for path in sorted(runs.glob("*_alt_*.json")):
        table(path)
