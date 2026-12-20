"""CPU sensitivity on cached final-block activations. Never update fitted weights."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "revision/qwen_transfer"


def stability(scores):
    if scores.ndim != 2 or len(scores) != 20 or not np.isfinite(scores).all():
        raise ValueError("Expected twenty discovery rows")
    samples = np.random.default_rng(20261219).integers(20, size=(20000, 20))
    means = scores[samples].mean(1)
    ties = means == means.max(1, keepdims=True)
    return (ties / ties.sum(1, keepdims=True)).mean(0)


def paired(x):
    if x.shape != (50,) or not np.isfinite(x).all():
        raise ValueError("Expected fifty paired items")
    # Same indices for every contrast
    draws = np.random.default_rng(20261219).choice(x, (20000, 50)).mean(1)
    return [float(x.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def run(folder, model, name):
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

    discovery = np.column_stack([kl(slice(20), h, 0.0) for h in range(n)])
    freq = stability(discovery)
    h = int(fit["heads"][0])
    original = json.loads((ROOT / name / "replay.json").read_text())
    native = json.loads((ROOT / name / "native.json").read_text())
    np.testing.assert_array_equal(fit["heads"], original["heads"])
    values = {
        key: kl(slice(20, None), h, v)
        for key, v in [
            ("zero", 0.0),
            ("mean", fit["mean"]),
            ("learned", fit["learned"]),
        ]
    }
    return dict(
        max_logit_delta=drift,
        original_head=h,
        cpu_head=int(discovery.mean(0).argmax()),
        original_head_fraction=float(freq[h]),
        selection_frequencies=freq.tolist(),
        native_kl={k: native[k]["kl"] for k in values},
        cpu_kl={k: paired(v) for k, v in values.items()},
        learned_minus_mean=paired(values["learned"] - values["mean"]),
        learned_minus_zero=paired(values["learned"] - values["zero"]),
    )


def split_stability(model):
    from itertools import combinations

    data = json.loads(
        (
            ROOT.parents[1]
            / "neurips/experiment_results"
            / f"{model}_camera_ready_robustness.json"
        ).read_text()
    )
    rows = data["c1_partition_sensitivity"]["partitions"]
    selected = [set(map(tuple, row["candidate_heads"])) for row in rows]
    if (
        len(rows) != 20
        or len(set(r["seed"] for r in rows)) != 20
        or any(len(x) != 5 for x in selected)
    ):
        raise ValueError("Unexpected head partitions")
    pairs = list(combinations(selected, 2))
    return dict(
        unique_heads=len(set.union(*selected)),
        common_heads=len(set.intersection(*selected)),
        identical_pairs=sum(u == v for u, v in pairs),
        pairs=len(pairs),
        mean_jaccard=np.mean([len(u & v) / len(u | v) for u, v in pairs]),
    )


if __name__ == "__main__":
    p = Path(sys.argv[1])
    results = {
        k: run(d, m, k)
        for k, d, m in [("1.7b", p / "small", "qwen17q"), ("8b", p, "qwen8q")]
    }
    results["copying"] = {m: split_stability(m) for m in ("gpt2", "distilgpt2")}
    print(json.dumps(results, indent=2, allow_nan=False))
