"""Extra, exploratory generalization and early-token tests."""

from .evaluate import *
from .data import tok
from src.dataset import get_ioi_tasks
import numpy as np


def build(task):
    seen = {
        tuple(e["group"])
        for items in json.loads((ROOT / (task + ".json")).read_text()).values()
        for e in items
    }
    out = []
    if task == "ioi":
        for e in get_ioi_tasks(tok, 1800, 567):
            key = tuple(sorted([e["io"], e["s"]]))
            if key in seen or e["template"] not in (4, 12):
                continue
            seen.add(key)
            out.append(
                dict(
                    cids=tok.encode(e["prompt"]),
                    kids=tok.encode(e["abc_prompt"]),
                    target=tok.encode(e["io"])[0],
                    foil=tok.encode(e["s"])[0],
                    group=key,
                )
            )
            if len(out) == 100:
                break
    else:
        for i, e in enumerate(rows(task, "test")):
            noun = ["trial", "show", "season", "operation"][i % 4]
            if len(out) == 100:
                break
            key = (noun, *e["group"][1:])
            if key in seen:
                continue
            seen.add(key)
            src = e["group"][0]
            out.append(
                dict(
                    cids=tok.encode(e["c"].replace(src, noun, 1)),
                    kids=tok.encode(e["k"].replace(src, noun, 1)),
                    target=e["target"],
                    foil=e["foil"],
                    group=[noun, *e["group"][1:]],
                )
            )
    assert len(out) == len({tuple(e["group"]) for e in out}) == 100
    for row in out:
        assert len(row["cids"]) == len(row["kids"])
        assert sum(x != y for x, y in zip(row["cids"], row["kids"])) == 1
    return out


def early(c, k, site):
    l, h = site
    proj = m.h[l].attn.c_proj
    sl = slice(h * 64, h * 64 + 64)

    def save(mod, args):
        donor.append(args[0][:, -5, sl].clone())

    def patch(mod, args):
        z = args[0].clone()
        z[:, -5, sl] = donor[0]
        return (z,)

    donor = []
    assert (c.ids[:, -5] != k.ids[:, -5]).all()
    for base, fn in [(c, save), (k, patch)]:
        hook = proj.register_forward_pre_hook(fn)
        try:
            result = m(base.ids, use_cache=False).last_hidden_state[:, -1]
        finally:
            hook.remove()
    return k.output(result)


def run(task):
    data = build(task)
    top, _, a, b, _ = selected(task)
    c, k = Cache(task, data), Cache(task, data, "k")
    d = dict(
        clean=c.output(c.base),
        corrupt=k.output(k.base),
        restore=k.run(c.patch(top)),
        free=c.run({a: 0.0}),
        freeze=c.run({a: 0.0, **c.patch(b)}),
    )
    if task == "gt":
        discovery = json.loads((ROOT / "runs/gt_selection.json").read_text())[
            "recovery"
        ]
        for l in (1, 3, 5):
            h = int(np.argmax([np.mean(discovery[f"{l}.{h}"]) for h in range(12)]))
            d[f"early_{l}.{h}"] = early(c, k, (l, h))
    (ROOT / "runs" / f"{task}_generalization.json").write_text(
        json.dumps(dict(items=data, scores={k: v.tolist() for k, v in d.items()}))
    )


if __name__ == "__main__":
    for task in ["ioi", "gt"]:
        run(task)
