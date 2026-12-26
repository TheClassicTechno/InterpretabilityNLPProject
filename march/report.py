import numpy as np, json
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root / "runs"


def load(name):
    return json.loads((runs / (name + ".json")).read_text())


def stats(x, den=None):
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(20270201).integers(
        0, len(x), (10000, len(x)), dtype=np.int32
    )
    v = x[idx].mean(1)
    m = x.mean()
    if den is not None:
        d = den[idx].mean(1)
        assert np.quantile(d, 0.025) > 0
        m /= den.mean()
        v /= d
    return [round(float(z), 7) for z in (m, *np.quantile(v, [0.025, 0.975]))]


def summary(task):
    d = {k: np.asarray(v) for k, v in load(task + "_test").items()}
    sel = load(task + "_selection")
    c, k, f, b = d["clean"], d["corrupt"], d["free"], d["freeze"]
    gap = c - k
    rec = d["restore_top"] - k
    ctrl = d["restore_control"] - k
    rnd = np.mean([d["random_" + str(i)] for i in range(20)], axis=0)
    effects = dict(
        clean=c,
        corrupt=k,
        gap=gap,
        recovery=rec,
        reverse=c - d["reverse_top"],
        random_heads=ctrl,
        over_control=rec - ctrl,
        unrelated=d["unrelated"] - k,
        matched_minus_unrelated=d["restore_top"] - d["unrelated"],
        alt_recovery=d["alt_restore"] - d["alt"],
        alt_damage=c - d["alt_reverse"],
        free_drop=c - f,
        frozen_drop=c - b,
        repair=f - b,
        control_repair=f - rnd,
        over_random_repair=rnd - b,
        mean_repair=d["mean_free"] - d["mean_freeze"],
        interaction=(c - d["zero_ab"]) - (c - f) - (c - d["zero_b"]),
    )
    for key, val in d.items():
        if key.startswith("restore_") and "." in key:
            effects[key] = val - k
            rev = key.replace("restore", "reverse")
            effects[rev] = c - d[rev]
        if key.startswith("single_"):
            effects[key] = f - val
    effects["joint_minus_sum"] = rec - sum(
        effects[f"restore_{l}.{h}"] for l, h in sel["top"]
    )
    if task == "ioi":
        effects["triple_repair"] = d["triple"] - d["triple_frozen"]
        effects["triple_drop"] = c - d["triple"]
    else:
        effects.update(sharpness=d["sharpness"], mass=d["mass"])
        rows = json.loads((root / "gt.json").read_text())["test"]
        y = np.array([e["target"] for e in rows])
        larger = np.array([e["foil"] for e in rows]) > y
        for mask, key in [(larger, "higher"), (~larger, "lower")]:
            effects[key] = effects["alt_recovery"][mask]
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        labels = np.unique(y)

        def avg(v):
            return np.stack([v[y == i].mean(0) for i in labels])

        ax = axs[0]
        heat = ax.pcolormesh(
            np.arange(100),
            labels,
            avg(d["suffix"]),
            shading="nearest",
            cmap="magma",
            norm=matplotlib.colors.PowerNorm(gamma=0.5),
        )
        fig.colorbar(heat, ax=ax, shrink=0.85)
        ax.plot(labels, labels, "w--", lw=0.7)
        ax.set(
            xlabel="Predicted suffix",
            ylabel="Start suffix",
            title="Next-token probability",
        )
        for key in ["clean", "sharpness", "mass"]:
            axs[1].plot(
                labels,
                avg(effects[key]),
                label={
                    "clean": "Probability difference",
                    "sharpness": "Cutoff sharpness",
                    "mass": "Suffix mass",
                }[key],
            )
        axs[1].legend()
        axs[1].set(xlabel="Start suffix", title="Greater-Than on 600 held-out prompts")
        fig.savefig(runs / "years.png", dpi=150)
        plt.close(fig)
    report = {key: stats(val) for key, val in effects.items()}
    report["fraction"] = stats(rec, gap)
    ranks = np.array(list(sel["recovery"].values()))
    idx = np.random.default_rng(20270201).integers(0, 200, (1000, 200))
    winners = np.stack([ranks[:, i].mean(1).argsort()[-5:] for i in idx])
    report["top5_frequency"] = {
        key: float((winners == i).any(1).mean())
        for i, key in enumerate(sel["recovery"])
    }
    return report


if __name__ == "__main__":
    for task in ["ioi", "gt"]:
        if not (runs / (task + "_test.json")).exists():
            continue
        report = summary(task)
        (runs / (task + "_summary.json")).write_text(json.dumps(report, indent=2))
        print(
            task,
            {
                k: report[k]
                for k in [
                    "gap",
                    "recovery",
                    "fraction",
                    "free_drop",
                    "frozen_drop",
                    "repair",
                    "over_random_repair",
                    "mean_repair",
                ]
            },
        )
