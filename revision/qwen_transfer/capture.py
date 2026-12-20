"""Cache last-position inputs for exact last-block replay on MMLU-Pro validation."""

from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
import mlx.core as mx
import mlx.nn as nn
import json, sys
import numpy as np


class Tap(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer

    def __call__(self, z):
        self.value = z[:, -1, :]
        return self.proj(z)


def capture(path):
    model, tok = load(path)
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )
    last = model.model.layers[-1]
    old = last.self_attn.o_proj
    tap = Tap(old)
    letters = "ABCDEFGHIJ"
    answers = [tok.encode(s, add_special_tokens=False) for s in letters]
    assert all(len(x) == 1 for x in answers)
    ids = mx.array([x[0] for x in answers])
    records = []
    for i, item in enumerate(json.load(open("questions.json"))):
        query = (
            item["q"]
            + "\n"
            + "\n".join(k + ". " + v for k, v in zip(letters, item["choices"]))
            + "\nAnswer with the correct letter only."
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": query}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = mx.array([prompt])
        h = model.model.embed_tokens(tokens)
        mask = create_attention_mask(h, None)
        for layer in model.model.layers[:-1]:
            h = layer(h, mask, None)
        last.self_attn.o_proj = tap
        try:
            y = last(h, mask, None)
            logits = project(model.model.norm(y[:, -1, :]))[:, ids]
            x, z = h[:, -1, :], tap.value
            mx.eval(x, z, logits)
        finally:
            last.self_attn.o_proj = old
        if i == 0:
            orig = project(model.model(tokens)[:, -1, :])[:, ids]
            print("identity", mx.max(mx.abs(orig - logits)).item(), flush=True)
            assert mx.allclose(orig, logits).item()
        records.append([np.asarray(a.astype(mx.float32)) for a in (x, z, logits)])
        if (i + 1) % 10 == 0:
            print(i + 1, flush=True)
            np.savez(
                "states.npz",
                x=np.concatenate([a[0] for a in records]),
                z=np.concatenate([a[1] for a in records]),
                base=np.concatenate([a[2] for a in records]),
                ids=np.asarray(ids),
            )


if __name__ == "__main__":
    capture(sys.argv[1])
