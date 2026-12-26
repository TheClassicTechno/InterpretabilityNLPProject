import sys, random, time
from .model import *


def selected(task):
    d = json.loads((ROOT / "runs" / f"{task}_selection.json").read_text())
    return (
        list(map(tuple, d["top"])),
        list(map(tuple, d["controls"])),
        tuple(d["a"]),
        list(map(tuple, d["b"])),
        [list(map(tuple, x)) for x in d["sets"]],
    )


def donors(data):
    r = random.Random(20270104)
    return [
        r.choice(
            [
                i
                for i, e in enumerate(data)
                if e["template"] == x["template"]
                and e["target"] != x["target"]
                and len(e["cids"]) == len(x["cids"])
            ]
        )
        for x in data
    ]


def evaluate(task):
    top, controls, a, b, sets = selected(task)
    data = rows(task, "test")
    other = donors(data)
    mean = Cache(task, rows(task, "fit")).get(a).mean(0)
    out = {}

    def save(k, x):
        assert t.isfinite(x).all()
        out.setdefault(k, []).extend(x.tolist())

    for j in range(0, len(data), 100):
        part = data[j : j + 100]
        c, k, alt = [Cache(task, part, key) for key in ("c", "k", "alt")]
        unrelated = Cache(task, [data[i] for i in other[j : j + 100]])
        s = c.output(c.base)
        save("clean", s)
        save("corrupt", k.output(k.base))
        save("alt", alt.output(alt.base))
        sites = (
            top
            + controls
            + (
                [(9, 6), (9, 9), (10, 0)]
                if task == "ioi"
                else [(l, -1) for l in range(12)]
            )
        )
        groups = {f"{l}.{h}": [(l, h)] for l, h in sites}
        groups.update(top=top, control=controls)
        for name, group in groups.items():
            save("restore_" + name, k.run(c.patch(group)))
            save("reverse_" + name, c.run(k.patch(group)))
        save("unrelated", k.run(unrelated.patch(top)))
        save("alt_restore", alt.run(c.patch(top)))
        save("alt_reverse", c.run(alt.patch(top)))
        if task == "gt":
            p = (c.base @ W.T).softmax(1)[:, years]
            save("suffix", p)
            save("sharpness", p[c.i, c.y + 1] - p[c.i, c.y - 1])
            save("mass", p.sum(1))
        free = c.run({a: 0.0})
        freeze = c.run({a: 0.0, **c.patch(b)})
        check = c.run(c.patch(b))
        assert (check - s).abs().max() < 1e-8
        save("free", free)
        save("freeze", freeze)
        save("check", check)
        save("mean_free", c.run({a: mean}))
        save("mean_freeze", c.run({a: mean, **c.patch(b)}))
        for i, group in enumerate(sets):
            save(f"random_{i}", c.run({a: 0.0, **c.patch(group)}))
        for l, h in b:
            save(f"single_{l}.{h}", c.run({a: 0.0, (l, h): c.get((l, h))}))
        zero = dict.fromkeys(b, 0.0)
        save("zero_b", c.run(zero))
        save("zero_ab", c.run({a: 0.0, **zero}))
        if task == "ioi":
            triple = dict.fromkeys([(9, 6), (9, 9), (10, 0)], 0.0)
            save("triple", c.run(triple))
            save("triple_frozen", c.run({**triple, **c.patch([(11, 2), (11, 9)])}))
        print(task, j, time.time(), flush=True)
        del c, k, alt, unrelated
    out["donor"] = other
    assert all(len(x) == 600 for x in out.values())
    (ROOT / "runs" / f"{task}_test.json").write_text(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    evaluate(sys.argv[1])
