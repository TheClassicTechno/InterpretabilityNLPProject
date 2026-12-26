"""Summarize exploratory runs without loading model weights."""

from .report import *


def alt(path):
    raw = json.loads(path.read_text())
    d = {k: np.array(v) for k, v in raw["rows"].items()}
    assert all(len(v) == 600 and np.isfinite(v).all() for v in d.values())
    r = {k: stats(v) for k, v in d.items() if not k.startswith("random")}
    for suf in ["", "_kl"]:
        fits = np.array([d[f"fit{s}" + suf] for s in (11, 22, 33)])
        r["learned" + suf] = stats(fits.mean(0))
        r["learned_minus_mean" + suf] = stats(fits.mean(0) - d["mean" + suf])
    randoms = np.array([d["random" + str(i)] for i in range(50)])
    r["random_average"] = stats(randoms.mean(0))
    r["direction_minus_random"] = stats(d["k_dir"] - randoms.mean(0))
    r["random_direction_means"] = randoms.mean(1).tolist()
    r["best"] = raw["meta"]["best"]
    return r


def large(path):
    raw = json.loads(path.read_text())
    gap = np.array([c - k for i, c, k, _ in raw["pilot"]])
    report = dict(pilot_gap=stats(gap), coverage=raw["coverage"])
    if "test" in raw:
        d = {k: np.array([e[k] for e in raw["test"]]) for k in raw["test"][0]}
        report.update(
            n=len(d["i"]),
            gap=stats(d["clean"] - d["corrupt"]),
            drop=stats(d["clean"] - d["free"]),
            frozen_drop=stats(d["clean"] - d["frozen"]),
            repair=stats(d["free"] - d["frozen"]),
            over_control=stats(d["control"] - d["frozen"]),
            restoration=stats(d["restore"] - d["corrupt"]),
            damage=stats(d["clean"] - d["reverse"]),
        )
        for key in ["a", "b", "control"]:
            l, h = raw[key]
            report[key] = [raw["offset"] + l, h]
    return report


if __name__ == "__main__":
    result = {}
    for path in sorted(runs.glob("*_alt_*.json")):
        result[path.stem] = alt(path)
    for path in sorted(runs.glob("qwen_*.json")):
        result[path.stem] = large(path)
    for path in sorted(runs.glob("*_generalization.json")):
        raw = json.loads(path.read_text())
        d = {k: np.array(v) for k, v in raw["scores"].items()}
        result[path.stem] = dict(
            gap=stats(d["clean"] - d["corrupt"]),
            recovery=stats(d["restore"] - d["corrupt"]),
            repair=stats(d["free"] - d["freeze"]),
        )
        for k in d:
            if k.startswith("early"):
                result[path.stem][k] = stats(d[k] - d["corrupt"])
    (runs / "extensions.json").write_text(json.dumps(result, indent=2))
    for k, r in result.items():
        print(
            k,
            {
                n: v
                for n, v in r.items()
                if n
                in [
                    "learned_minus_mean_kl",
                    "k_dir",
                    "k_full",
                    "random_average",
                    "pilot_gap",
                    "repair",
                    "restoration",
                    "recovery",
                ]
            },
        )
