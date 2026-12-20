from pathlib import Path
import json, sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extensions_dec20"))
import refit


def recreate(cache, name, out):
    tag = "qwen8q" if name == "8b" else "qwen17q"
    records = []
    for label in ["fixed", "refit", "split", "subject"]:
        extra = None
        if label == "subject":
            train = json.loads((out / "items.json").read_text())["train"]
            order = np.load(cache / "fitted.npz")["order"]
            extra = np.argsort(order)[train].astype(np.int32)
        r = refit.run(
            cache, tag, name, label == "fixed", label == "split", records, extra
        )
        if extra is None:
            old = json.loads(
                (Path("../extensions_dec20") / f"{label}_{name}.json").read_text()
            )
            assert old == r, label
        print(name, label, len(records), flush=True)
        np.savez(
            out / f"{name}_fits.npz",
            **{
                str(i) + k: v
                for i, row in enumerate(records)
                for k, v in zip(["head", "mean", "learned", "test"], row)
            },
        )


if __name__ == "__main__":
    m = Path(sys.argv[1])
    for n, c in [("1.7b", m / "small"), ("8b", m)]:
        recreate(c, n, Path(sys.argv[2]))
