"""Independent full-sequence check of frozen test predictions and controls."""

import sys
from .evaluate import selected
from .model import *


def verify(task):
    top, _, a, b, _ = selected(task)
    saved = json.loads((ROOT / "runs" / f"{task}_test.json").read_text())
    ids = list(range(0, 600, 20))
    d = [rows(task, "test")[i] for i in ids]
    c, k = Cache(task, d), Cache(task, d, "k")
    result = {}
    for name, base, edit in [
        ("free", c, {a: 0.0}),
        ("freeze", c, {a: 0.0, **c.patch(b)}),
        ("restore_top", k, c.patch(top)),
        ("reverse_top", c, k.patch(top)),
    ]:
        x = native(base, edit)
        logits = x @ W.T
        y = (
            logits[base.i, c.y] - logits[base.i, c.f]
            if task == "ioi"
            else pd(logits.softmax(1)[:, years], c.y)
        )
        err = (y - t.tensor(saved[name], dtype=t.double)[ids]).abs().max().item()
        result[name] = err
        assert err < 1e-8
    layer, h = a
    z = c.z[layer].flatten(1)
    proj = m.h[layer].attn.c_proj
    sl = slice(64 * h, 64 * h + 64)
    zero = z.clone()
    zero[:, sl] = 0
    assert t.allclose(proj(zero), proj(z) - z[:, sl] @ proj.weight[sl], atol=1e-10)
    assert t.equal(native(c, {}), c.base)
    p = t.zeros(1, 100)
    p[0, 35:37] = t.tensor([0.25, 0.75])
    assert pd(p, t.tensor([35])).item() == 0.5
    print(task, result, flush=True)
    (ROOT / "runs" / f"{task}_verified.json").write_text(json.dumps(result))


if __name__ == "__main__":
    verify(sys.argv[1])
