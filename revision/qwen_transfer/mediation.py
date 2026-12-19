"""Measure last-layer response to penultimate intervention using clean-head restoration."""

from capture import Tap
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
import json, sys, numpy as np


def run(path):
    model, tok = load(path)
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )
    first, last = model.model.layers[-2:]
    old1, old2 = first.self_attn.o_proj, last.self_attn.o_proj
    tap = Tap(old2)
    count = last.num_attention_heads
    ids = mx.array(np.load("states.npz")["ids"])

    class Lesion(Tap):
        def __call__(self, z):
            w = z.shape[-1] // count
            clean = z[:, -1, :]
            altered = mx.concatenate(
                [
                    clean[:, : source * w],
                    mx.zeros_like(clean[:, source * w : (source + 1) * w]),
                    clean[:, (source + 1) * w :],
                ],
                axis=-1,
            )
            return self.proj(
                mx.concatenate([z[:, :-1, :], altered[:, None, :]], axis=1)
            )

    source = json.load(open("replay.json"))["heads"][0]
    lesion = Lesion(old1)

    def score(x, z, a):
        h = x + old2(z)
        y = h + last.mlp(last.post_attention_layernorm(h))
        v = project(model.model.norm(y))[:, ids].astype(mx.float32)
        return v[:, a] - mx.logsumexp(v, axis=1)

    out = []
    for item in json.load(open("questions.json")):
        q = (
            item["q"]
            + "\n"
            + "\n".join(k + ". " + v for k, v in zip("ABCDEFGHIJ", item["choices"]))
            + "\nAnswer with the correct letter only."
        )
        tokens = mx.array(
            [
                tok.apply_chat_template(
                    [{"role": "user", "content": q}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            ]
        )
        h = model.model.embed_tokens(tokens)
        mask = create_attention_mask(h, None)
        for layer in model.model.layers[:-2]:
            h = layer(h, mask, None)
        try:
            last.self_attn.o_proj = tap
            clean = first(h, mask, None)
            last(clean, mask, None)
            z0 = tap.value
            first.self_attn.o_proj = lesion
            changed = first(h, mask, None)
            last(changed, mask, None)
            z1 = tap.value
        finally:
            first.self_attn.o_proj = old1
            last.self_attn.o_proj = old2
        w = z0.shape[1] // count
        swaps = [
            mx.concatenate(
                [z1[:, : i * w], z0[:, i * w : (i + 1) * w], z1[:, (i + 1) * w :]],
                axis=1,
            )
            for i in range(count)
        ]
        z = mx.concatenate([z0, z1, z0] + swaps, axis=0)
        x = mx.concatenate(
            [clean[:, -1, :]] + [changed[:, -1, :]] * (count + 2), axis=0
        )
        out.append(np.array(score(x, z, item["answer"])))
    rows = np.stack(out)[np.random.default_rng(20261218).permutation(70)]
    rescue = rows[:, 1:2] - rows[:, 3:]
    candidate = int(rescue[:20].mean(axis=0).argmax())

    def summary(v):
        t = v[20:]
        return dict(
            mean=float(t.mean()),
            ci=np.percentile(
                np.random.default_rng(20261218).choice(t, (10000, len(t))).mean(axis=1),
                [2.5, 97.5],
            ).tolist(),
        )

    print(
        json.dumps(
            dict(
                source_head=source,
                candidate=candidate,
                lesion_drop=summary(rows[:, 0] - rows[:, 1]),
                downstream_change=summary(rows[:, 1] - rows[:, 2]),
                candidate_change=summary(rescue[:, candidate]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
