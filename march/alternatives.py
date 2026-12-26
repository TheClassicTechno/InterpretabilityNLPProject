"""Learn constant vectors with full-vocabulary KL and run directional controls."""

import copy, sys, time
from .evaluate import selected, donors
from .model import *


def subset(c, idx, l):
    d = copy.copy(c)
    d.n = len(idx)
    d.i = t.arange(d.n)
    d.last = c.last[idx]
    d.x = {l: c.x[l][idx]}
    d.z = {l: c.z[l][idx]}
    d.kv = {j: c.kv[j][idx] for j in range(l + 1, 12)}
    return d


def logp(x):
    return (x @ W.T).log_softmax(-1)


def kl(ref, x):
    return (ref.exp() * (ref - logp(x))).sum(-1)


def learn(fit, tune, site):
    ref = logp(fit.base)
    valid = logp(tune.base)
    runs = {}
    for rate in [0.002, 0.02]:
        for seed in [11, 22, 33]:
            g = t.Generator().manual_seed(seed)
            v = fit.get(site).mean(0).requires_grad_()
            opt = t.optim.Adam([v], lr=rate)
            for step in range(41):
                if step % 10 == 0:
                    with t.no_grad():
                        loss = kl(valid, tune.replay({site: v})).mean().item()
                        runs.setdefault((rate, step), []).append((loss, v.clone()))
                if step == 40:
                    break
                idx = t.randperm(fit.n, generator=g)[:16]
                batch = subset(fit, idx, site[0])
                opt.zero_grad()
                kl(ref[idx], batch.replay({site: v})).mean().backward()
                assert t.isfinite(v.grad).all() and v.grad.norm() > 0
                opt.step()
    best = min(runs, key=lambda key: sum(loss for loss, _ in runs[key]))
    return [v for loss, v in runs[best]], dict(
        best=best,
        tune={str(key): [loss for loss, v in vals] for key, vals in runs.items()},
    )


def unit(x):
    assert x.norm() > 1e-12
    return x / x.norm()


def alternatives(task):
    top = selected(task)[0][0]
    fit = Cache(task, rows(task, "fit"))
    fit_k = Cache(task, rows(task, "fit"), "k")
    tune = Cache(task, rows(task, "tune"))
    test = rows(task, "test")
    other = donors(test)
    # Keep only the suffix needed by both sites. Earlier tokens are immutable.
    low = min(A[0], top[0])

    def trim(c):
        for key in ["x", "z", "kv"]:
            values = getattr(c, key)
            for i in range(low):
                values[i] = None
        c.mlp = []
        return c

    trim(fit)
    trim(fit_k)
    trim(tune)
    cache = {}

    def lookup(j, key, part):
        if (j, key) not in cache:
            cache[j, key] = trim(Cache(task, part, key))
        return cache[j, key]

    for site in dict.fromkeys([A, top]):
        out = {}
        prefix = ROOT / "runs" / f"{task}_alt_{site[0]}.{site[1]}.json"
        print("fitting", site, time.time(), flush=True)
        vectors, meta = learn(fit, tune, site)
        print(site, meta["best"], time.time(), flush=True)
        g = t.Generator().manual_seed(20270104)
        delta = fit.get(site) - fit_k.get(site)
        u = unit(delta.mean(0))
        shuffled = unit(
            (delta * (2 * t.randint(2, (fit.n, 1), generator=g) - 1)).mean(0)
        )
        randoms = [unit(t.randn(64, generator=g, dtype=t.double)) for _ in range(50)]
        meta.update(
            direction=u.tolist(), vectors=[v.tolist() for v in vectors], site=site
        )

        def save(key, x):
            assert t.isfinite(x).all()
            out.setdefault(key, []).extend(x.tolist())

        for j in range(0, len(test), 100):
            part = test[j : j + 100]
            c = lookup(j, "c", part)
            clean = c.output(c.base)
            z = c.get(site)
            ref = logp(c.base)
            donor = t.stack(
                [
                    lookup(
                        i // 100 * 100, "c", test[i // 100 * 100 : i // 100 * 100 + 100]
                    ).get(site)[i % 100]
                    for i in other[j : j + 100]
                ]
            )

            def evaluate(cache, v, ref, base, key):
                x = cache.replay({site: v})
                score = cache.output(x)
                save(key, score - base)
                save(key + "_kl", kl(ref, x))
                if task == "ioi":
                    save(key + "_flip", ((base > 0) & (score <= 0)).double())

            for key, v in [
                ("zero", 0.0),
                ("mean", fit.get(site).mean(0)),
                ("resample", donor),
            ] + list(zip(["fit11", "fit22", "fit33"], vectors)):
                evaluate(c, v, ref, clean, key)
            for key in ["k", "alt", "neutral"]:
                k = lookup(j, key, part)
                base = k.output(k.base)
                refk = logp(k.base)
                zk = k.get(site)
                d = z - zk

                def project(direction):
                    return (d @ direction)[:, None] * direction

                change = project(u)
                complement = d - change
                assert t.allclose(change + complement, d, atol=1e-12)
                save(key + "_norm", change.norm(dim=1))
                save(key + "_full_norm", d.norm(dim=1))
                for label, update in [
                    ("dir", change),
                    ("complement", complement),
                    ("full", d),
                    ("shuffled", project(shuffled)),
                    ("normctrl", change.norm(dim=1)[:, None] * randoms[0]),
                ]:
                    evaluate(k, zk + update, refk, base, key + "_" + label)
                evaluate(c, z - change, ref, clean, key + "_reverse")
                if key == "k":
                    for i, direction in enumerate(randoms):
                        x = k.replay({site: zk + project(direction)})
                        save("random" + str(i), k.output(x) - base)
                del k
            print(task, site, j, time.time(), flush=True)
        prefix.write_text(json.dumps(dict(meta=meta, rows=out), allow_nan=False))


if __name__ == "__main__":
    alternatives(sys.argv[1])
