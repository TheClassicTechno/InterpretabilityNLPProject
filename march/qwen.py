"""Matched Qwen3 IOI. Execute with MLX in the existing local MLX environment."""

from pathlib import Path
import json, time, sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

root = Path(__file__).resolve().parent
data = json.loads((root / "ioi.json").read_text())


class Edit(nn.Module):
    def __init__(self, proj, changes):
        super().__init__()
        self.proj = proj
        self.changes = changes

    def __call__(self, z):
        for h, v in self.changes:
            start = h * 128
            z = mx.concatenate(
                [
                    z[:, :-1],
                    mx.concatenate(
                        [z[:, -1:, :start], v, z[:, -1:, start + 128 :]], axis=-1
                    ),
                ],
                axis=1,
            )
        self.z = z[:, -1:, :]
        return self.proj(z)


def main(path, label):
    model, tok = load(path)
    layers = model.model.layers
    n = model.args.num_attention_heads
    assert model.args.head_dim == 128
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    prefix = tok.apply_chat_template(
        [dict(role="user", content="Complete the sentence with just the next name.")],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )

    # The fixed sentence is the start of the assistant's non-thinking completion.
    def items(split):
        for i, e in enumerate(data[split]):
            names = [" " + x.strip() for x in e["group"]]
            a = next(x for x in names if e["c"].count(x) == 1)
            b = next(x for x in names if e["c"].count(x) == 2)
            x, y = encode(e["c"]), encode(e["k"])
            if len(x) != len(y) or sum(u != v for u, v in zip(x, y)) != 1:
                continue
            if any(
                len(encode(w)) != 1
                or any(encode(s + w) != encode(s) + encode(w) for s in (e["c"], e["k"]))
                for w in (a, b)
            ):
                continue
            yield i, [prefix + x, prefix + y], encode(a)[0], encode(b)[0]

    def prepare(ids):
        tokens = mx.array([ids])
        x = model.model.embed_tokens(tokens)
        mask = create_attention_mask(x, None)
        for layer in layers[:-3]:
            x = layer(x, mask, None)
        mx.eval(x)
        return x, mask, tokens

    def run(state, edits=None, verify=False):
        x, mask, tokens = state
        trace = {}
        hooks = []
        try:
            for j, layer in enumerate(layers[-3:]):
                proj = layer.self_attn.o_proj
                changes = []
                for (l, h), v in (edits or {}).items():
                    if j == l:
                        changes.append(
                            (
                                h,
                                mx.zeros((1, 1, 128), dtype=x.dtype)
                                if v is None
                                else v,
                            )
                        )
                tap = Edit(proj, changes)
                layer.self_attn.o_proj = tap
                hooks.append((layer, proj))
                x = layer(x, mask, None)
                trace[j] = tap.z
            scores = project(model.model.norm(x)[:, -1:, :])[0, 0].astype(mx.float32)
            mx.eval(scores, *trace.values())
            if verify:
                direct = project(model.model(tokens)[:, -1:, :])[0, 0].astype(
                    mx.float32
                )
                assert mx.array_equal(scores, direct).item()
            return (scores[io] - scores[sub]).item(), trace
        finally:
            for layer, proj in hooks:
                layer.self_attn.o_proj = proj

    def take(trace, site):
        l, h = site
        return trace[l][:, :, 128 * h : 128 * (h + 1)]

    start = time.time()
    available = {key: list(items(key)) for key in ["pilot", "discovery", "test"]}
    save = dict(
        coverage={k: len(v) for k, v in available.items()},
        prefix=prefix,
        offset=len(layers) - 3,
    )
    out = root / "runs" / f"qwen_{label}.json"

    def write():
        save["seconds"] = time.time() - start
        save["peak_bytes"] = mx.get_peak_memory()
        out.write_text(json.dumps(save, allow_nan=False))

    pilot = []
    for i, ids, io, sub in available["pilot"][:32]:
        c = prepare(ids[0])
        k = prepare(ids[1])
        clean, tr = run(c, verify=True)
        corrupt, _ = run(k, verify=True)
        lesion, _ = run(c, {(1, 0): None}, verify=True)
        assert run(c, {(2, 0): take(tr, (2, 0))})[0] == clean
        pilot.append([i, clean, corrupt, lesion])
    save["pilot"] = pilot
    write()
    gap = np.array([x - y for i, x, y, z in pilot])
    print(
        label,
        save["coverage"],
        gap.mean(),
        gap.std() / len(gap) ** 0.5,
        time.time() - start,
        flush=True,
    )
    if gap.mean() <= 1.96 * gap.std(ddof=1) / len(gap) ** 0.5:
        return
    sites = [(l, int(h)) for l in (0, 1) for h in np.linspace(0, n - 1, 8, dtype=int)]
    drops = []
    cache = []
    for i, ids, io, sub in available["discovery"][:40]:
        c = prepare(ids[0])
        clean, tr = run(c)
        drops.append([clean - run(c, {s: None})[0] for s in sites])
        cache.append((i, c, io, sub, tr))
    save.update(sites=sites, drops=drops, discovery_ids=[x[0] for x in cache])
    write()
    if np.mean(drops, 0).max() <= 0:
        return
    a = sites[np.mean(drops, 0).argmax()]
    candidates = [(l, h) for l in range(a[0] + 1, 3) for h in range(n)]
    responses = []
    for i, c, io, sub, tr in cache:
        free = run(c, {a: None})[0]
        responses.append(
            [free - run(c, {a: None, b: take(tr, b)})[0] for b in candidates]
        )
    b = candidates[np.mean(responses, 0).argmax()]
    control = (b[0], (b[1] + n // 2) % n)
    save.update(a=a, b=b, control=control, candidates=candidates, responses=responses)
    write()
    print(label, a, b, time.time() - start, flush=True)
    results = []
    for i, ids, io, sub in available["test"][:100]:
        c, k = map(prepare, ids)
        clean, tr = run(c)
        corrupt, tk = run(k)

        def score(site, lesion):
            return run(c, {**({a: None} if lesion else {}), site: take(tr, site)})[0]

        assert score(b, False) == clean
        results.append(
            dict(
                i=i,
                clean=clean,
                corrupt=corrupt,
                free=run(c, {a: None})[0],
                frozen=score(b, True),
                control=score(control, True),
                restore=run(k, {a: take(tr, a)})[0],
                reverse=run(c, {a: take(tk, a)})[0],
            )
        )
    save["test"] = results
    write()
    print(label, len(results), time.time() - start, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
