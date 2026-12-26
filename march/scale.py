"""Post hoc diagnostic. Hold final normalization denominator at its clean value."""

from .model import *
import numpy as np
from .report import stats


def residual(c, edit):
    saved = []
    hook = m.ln_f.register_forward_pre_hook(
        lambda module, args: saved.append(args[0].clone())
    )
    try:
        c.replay(edit)
    finally:
        hook.remove()
    return saved[0]


def score(c, x, den):
    h = (x - x.mean(-1, keepdim=True)) / den
    return c.output(h * m.ln_f.weight + m.ln_f.bias)


def run():
    test = rows("ioi", "test")
    out = dict(free=[], freeze=[], base=[], free_scale=[], frozen_scale=[])
    for j in range(0, len(test), 100):
        c = Cache("ioi", test[j : j + 100])
        clean = residual(c, c.patch([A]))

        def sd(x):
            return (x.var(-1, unbiased=False, keepdim=True) + m.ln_f.eps).sqrt()

        den = sd(clean)
        assert t.allclose(c.output(c.base), score(c, clean, den), atol=1e-9)
        free = residual(c, {A: 0.0})
        frozen = residual(c, {A: 0.0, **c.patch(B)})
        for key, v in [
            ("free", score(c, free, den)),
            ("freeze", score(c, frozen, den)),
            ("base", c.output(c.base)),
            ("free_scale", sd(free) / den),
            ("frozen_scale", sd(frozen) / den),
        ]:
            out[key].extend(v.flatten().tolist())
    d = {k: np.array(v) for k, v in out.items()}
    raw = json.loads((ROOT / "runs/ioi_test.json").read_text())
    response = d["free"] - d["freeze"]
    pilot = Cache("ioi", rows("ioi", "pilot"))
    r = repair(pilot).numpy()
    draws = (
        np.random.default_rng(20270201).choice(r - r.mean(), size=(10000, 600)) + 0.1
    )
    summary = dict(
        response=stats(response),
        frozen_drop=stats(d["base"] - d["freeze"]),
        change_from_original=stats(response - (np.array(raw["free"]) - raw["freeze"])),
        power_normal_test=float(
            np.mean(abs(draws.mean(1)) > 1.96 * draws.std(1, ddof=1) / np.sqrt(600))
        ),
    )
    print(summary)
    (ROOT / "runs/scale.json").write_text(json.dumps(dict(summary=summary, rows=out)))


if __name__ == "__main__":
    run()
