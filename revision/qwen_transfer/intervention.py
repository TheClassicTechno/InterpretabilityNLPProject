"""Last-layer conditional answer intervention study. All selection uses discovery only."""

import json, sys
import mlx.core as mx
from mlx_lm import load
import numpy as np


def study(path):
    data = np.load("states.npz")
    questions = json.load(open("questions.json"))
    assert (
        len(questions) == len(data["x"]) == 70
        and len(set(x["q"] for x in questions)) == 70
    )
    model, _ = load(path)
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )
    model.freeze()
    layer = model.model.layers[-1]
    head_count = layer.num_attention_heads
    order = np.random.default_rng(20261218).permutation(70)
    x, z = [mx.array(data[k][order]).astype(mx.bfloat16) for k in ("x", "z")]
    targets = np.array([questions[i]["answer"] for i in order])
    ids = mx.array(data["ids"])

    def logits(x, z):
        h = x + layer.self_attn.o_proj(z)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        return project(model.model.norm(h))[:, ids].astype(mx.float32)

    def logp(x, z):
        y = logits(x, z)
        return y - mx.logsumexp(y, axis=-1, keepdims=True)

    original = logp(x, z)
    replay = np.array(logits(x, z))
    delta = float(np.abs(replay - data["base"][order]).max())
    print("replay max delta", delta, file=sys.stderr)
    if delta > 0.5:
        raise ValueError("replay drift")
    width = z.shape[1] // head_count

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

    def kl(p, q):
        return mx.mean(mx.sum(mx.exp(p) * (p - q), axis=1))

    def score(h):
        return kl(
            original[:20], logp(x[:20], replace(z[:20], h, mx.zeros(width)))
        ).item()

    ranking = sorted(range(head_count), key=score, reverse=True)
    h, j = ranking[:2]
    mean = mx.mean(z[:20, h * width : (h + 1) * width].astype(mx.float32), axis=0)

    def loss(v):
        return kl(original[:20], logp(x[:20], replace(z[:20], h, v)))

    v = mean
    best = loss(mean).item()
    fitted = mean
    m = var = 0
    grad = mx.value_and_grad(loss)
    for step in range(1, 41):
        y, g = grad(v)
        m = 0.9 * m + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        v = v - 0.02 * (m / (1 - 0.9**step)) / (mx.sqrt(var / (1 - 0.999**step)) + 1e-8)
        mx.eval(v, m, var)
        cur = loss(v).item()
        if cur < best:
            best, fitted = cur, v
    np.savez(
        "fitted.npz",
        mean=np.array(mean),
        learned=np.array(fitted),
        heads=[h, j],
        order=order,
    )
    a = z[20:]
    base = np.array(original[20:])
    zero = mx.zeros(width)
    assignments = {
        "intact": a,
        "zero": replace(a, h, zero),
        "mean": replace(a, h, mean),
        "learned": replace(a, h, fitted),
        "other": replace(a, j, zero),
        "joint": replace(replace(a, h, zero), j, zero),
        "resample": replace(
            a, h, mx.roll(a[:, h * width : (h + 1) * width], 1, axis=0)
        ),
    }
    out = dict(
        heads=[h, j],
        replay_max=delta,
        discovery_mean_kl=loss(mean).item(),
        discovery_fitted_kl=best,
        eval={},
    )
    rows = np.arange(50)
    gold = targets[20:]
    effects = {}
    for key, b in assignments.items():
        q = np.array(logp(x[20:], b))
        effects[key] = base[rows, gold] - q[rows, gold]
        out["eval"][key] = dict(
            kl=float(np.mean(np.sum(np.exp(base) * (base - q), axis=1))),
            drop=float(effects[key].mean()),
            correct=int((q.argmax(1) == gold).sum()),
        )

    def ci(vals):
        return np.percentile(
            np.random.default_rng(20261218).choice(vals, (10000, 50)).mean(axis=1),
            [2.5, 97.5],
        ).tolist()

    dif = effects["joint"] - effects["zero"] - effects["other"]
    out.update(
        interaction=float(dif.mean()),
        interaction_ci=ci(dif),
        learned_minus_mean_ci=ci(effects["learned"] - effects["mean"]),
    )
    assert out["eval"]["intact"]["drop"] == 0 and best <= out["discovery_mean_kl"]
    native = {}
    for key, b in assignments.items():
        pred = mx.concatenate(
            [logits(x[20 + i : 21 + i], b[i : i + 1]) for i in range(50)]
        )
        lp = np.array(pred - mx.logsumexp(pred, axis=-1, keepdims=True))
        if key == "intact":
            reference = lp
            out["single_item_replay_max"] = float(
                np.abs(np.array(pred) - data["base"][order[20:]]).max()
            )
        native[key] = dict(
            kl=float(np.mean(np.sum(np.exp(reference) * (reference - lp), axis=1))),
            correct=int((lp.argmax(axis=1) == gold).sum()),
            drop=float((reference[rows, gold] - lp[rows, gold]).mean()),
        )
    out["single_item"] = native
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    study(sys.argv[1])
