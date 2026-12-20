"""CPU sensitivity on cached final-block activations. Never update fitted weights."""

import json
import sys
from pathlib import Path

import numpy as np


def run(folder, model, name, fixed=False, split=False, export=None, extra=None):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    from mlx_lm import load

    net, _ = load(str(folder / model))
    layer = net.model.layers[-1]
    output = net.model.embed_tokens if net.args.tie_word_embeddings else net.lm_head
    data = np.load(folder / "states.npz")
    fit = np.load(folder / "fitted.npz")
    order = fit["order"]
    np.testing.assert_array_equal(
        order, np.random.default_rng(20261218).permutation(70)
    )
    x, z = [mx.array(data[k][order]).astype(mx.bfloat16) for k in ("x", "z")]
    ids = mx.array(data["ids"])

    # Expand only the final block and the ten answer rows, then use CPU dense GEMM.
    def dense(m, idx=slice(None)):
        if m.bits != 4 or m.group_size != 64 or "bias" in m:
            raise ValueError("Unexpected quantization")
        mat = mx.dequantize(
            m.weight[idx], m.scales[idx], m.biases[idx], group_size=64, bits=4
        )
        wt = mat.astype(mx.float32).T
        mx.eval(wt)
        return lambda a: (a.astype(mx.float32) @ wt).astype(mx.bfloat16)

    project = dense(output, ids)
    for component, attr in [(layer.self_attn, "o_proj")] + [
        (layer.mlp, k + "_proj") for k in ("up", "gate", "down")
    ]:
        setattr(component, attr, dense(getattr(component, attr)))

    def logits(x, z):
        y = x + layer.self_attn.o_proj(z)
        y = y + layer.mlp(layer.post_attention_layernorm(y))
        return project(net.model.norm(y)).astype(mx.float32)

    def logp(y):
        return y - mx.logsumexp(y, axis=-1, keepdims=True)

    y = logits(x, z)
    drift = float(np.abs(np.array(y) - data["base"][order]).max())
    if not np.isfinite(drift) or drift > 0.5:
        raise ValueError(f"Intact logits drift {drift}")
    base = logp(y)
    n = layer.num_attention_heads
    w = z.shape[1] // n

    def kl(rows, h, val):
        b = h * w
        u = z[rows]
        repl = mx.broadcast_to(mx.array(val), (len(u), w)).astype(u.dtype)
        changed = mx.concatenate([u[:, :b], repl, u[:, b + w :]], axis=1)
        p = base[rows]
        q = logp(logits(x[rows], changed))
        return np.array(mx.sum(mx.exp(p) * (p - q), axis=1)).astype(float)

    discovery = np.column_stack(
        [kl(slice(70 if split or extra is not None else 20), h, 0.0) for h in range(n)]
    )

    full_x, full_z, full_p = x, z, base
    runs = []
    if split and fixed:
        raise ValueError("Use discovery-only selection on each new split")
    for idx, test in (partitions(split) if extra is None else [(extra,np.arange(20,70))]):
        ix = mx.array(idx)
        x, z, original = full_x[ix], full_z[ix], full_p[ix]
        h = int(
            discovery.mean(0).argmax() if fixed else discovery[idx].mean(0).argmax()
        )
        width = w

        def train_logp(x, z):
            return logp(logits(x, z))

        def replace(source, h, val):
            start = h * width
            return mx.concatenate(
                [
                    source[:, :start],
                    mx.broadcast_to(val, (len(source), width)).astype(source.dtype),
                    source[:, start + width :],
                ],
                axis=1,
            )

        def objective(p, q):
            return mx.mean(mx.sum(mx.exp(p) * (p - q), axis=1))

        mean = mx.mean(z[:20, h * width : (h + 1) * width].astype(mx.float32), axis=0)

        def loss(v):
            return objective(original[:20], train_logp(x[:20], replace(z[:20], h, v)))

        v = mean
        best = loss(mean).item()
        fitted = mean
        m = var = 0
        grad = mx.value_and_grad(loss)
        for step in range(1, 41):
            y, g = grad(v)
            m = 0.9 * m + 0.1 * g
            var = 0.999 * var + 0.001 * g * g
            v = v - 0.02 * (m / (1 - 0.9**step)) / (
                mx.sqrt(var / (1 - 0.999**step)) + 1e-8
            )
            mx.eval(v, m, var)
            cur = loss(v).item()
            if cur < best:
                best, fitted = cur, v

        start = loss(mean).item()
        if export is not None:
            export.append((h, np.asarray(mean), np.asarray(fitted),order[test] if extra is None else np.arange(70,100)))
        x, z = full_x, full_z
        if extra is not None:
            continue  # New subjects are scored only in the native model.
        vals = [
            kl(mx.array(test) if split else slice(20, None), h, t).mean()
            for t in (0.0, mean, fitted)
        ]
        if best > start or not np.isfinite([best, start, *vals]).all():
            raise ValueError("fit")
        runs.append(
            dict(
                head=h,
                unique=len(set(idx)),
                start=start,
                best=best,
                zero=vals[0],
                mean=vals[1],
                learned=vals[2],
            )
        )
    return dict(drift=drift, runs=runs)


def partitions(split):
    if split:
        rng = np.random.default_rng(20261221)
        for _ in range(10):
            order = rng.permutation(70).astype(np.int32)
            yield order[:20], order[20:]
    else:
        for idx in draw_indices():
            yield idx, np.arange(20, 70)


def draw_indices():
    return np.random.default_rng(20261220).integers(0, 20, (10, 20), dtype=np.int32)


if __name__ == "__main__":
    p = Path(sys.argv[1]).resolve()
    fixed = "--fixed" in sys.argv
    for key, d, m in [("1.7b", p / "small", "qwen17q"), ("8b", p, "qwen8q")]:
        split = "--split" in sys.argv
        result = run(d, m, key, fixed, split)
        Path(
            ("split_" if split else "fixed_" if fixed else "refit_") + key + ".json"
        ).write_text(json.dumps(result, indent=2, allow_nan=False))
