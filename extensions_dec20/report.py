import json, statistics
from collections import Counter
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def interpret(prefix):
    results = {}
    for name in ["1.7b", "8b"]:
        rr = read(prefix + name + ".json")["runs"]
        results[name] = dict(heads=Counter(r["head"] for r in rr))
        for k in ("zero", "mean"):
            x = [r["learned"] - r[k] for r in rr]
            results[name][k] = dict(
                better=sum(a < 0 for a in x),
                mean=statistics.mean(x),
                low=min(x),
                high=max(x),
            )
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            {k: interpret(k + "_") for k in ["fixed", "refit", "split"]}, indent=2
        )
    )
