import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path("../extensions_dec20").resolve()))
from refit import partitions


def analyze(name):
    rows = json.loads(Path(f"native_{name}.json").read_text())
    assert len(rows) == 31
    order = np.random.default_rng(20261218).permutation(70)
    out = {}
    for k, tag in enumerate(["fixed", "refit", "split"]):
        old = json.loads(Path(f"../extensions_dec20/{tag}_{name}.json").read_text())[
            "runs"
        ]
        vals = []
        for j, ((train, test), r) in enumerate(
            zip(partitions(tag == "split"), old, strict=True)
        ):
            data = rows[10 * k + j]
            assert (
                len(data) == 50
                and sorted(order[test]) == [x["index"] for x in data]
                and not set(train) & set(test)
            )
            assert {x["head"] for x in data} == {r["head"]}
            vals.append(means(data))
        out[tag] = {
            b: dict(
                wins=sum(x["learned"] < x[b] for x in vals),
                cpu_disagreements=sum(
                    (x["learned"] < x[b]) != (r["learned"] < r[b])
                    for x, r in zip(vals, old, strict=True)
                ),
            )
            for b in ("mean", "zero")
        }
    d = rows[-1]
    assert [x["index"] for x in d] == list(range(70, 100))
    out["fresh"] = means(d)
    for s in ["history", "math", "psychology"]:
        sub = [x for x in d if x["subject"] == s]
        assert len(sub) == 10
        out[s] = means(sub)
    return out


def means(d):
    a = np.array([[x[k] for k in ["zero", "mean", "learned"]] for x in d])
    assert np.isfinite(a).all() and a.min() >= -1e-10
    return dict(zip(["zero", "mean", "learned"], a.mean(0).tolist()))


if __name__ == "__main__":
    print(json.dumps({n: analyze(n) for n in ["1.7b", "8b"]}, indent=2))
