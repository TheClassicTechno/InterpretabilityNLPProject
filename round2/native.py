"""Repeat the final layer at full sequence length with frozen upstream activations."""

import sys, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "revision/qwen_transfer"))
from capture import Tap, load, create_attention_mask, mx


class Override(Tap):
    def __call__(self, z):
        if self.change is not None:
            h, v = self.change
            b = h * len(v)
            last = mx.concatenate(
                [
                    z[:, -1, :b],
                    mx.array(v)[None, :].astype(z.dtype),
                    z[:, -1, b + len(v) :],
                ],
                axis=-1,
            )
            z = mx.concatenate([z[:, :-1], last[:, None, :]], axis=1)
        return self.proj(z)


def run(cache, tmp, name):
    tag = "qwen8q" if name == "8b" else "qwen17q"
    fits = dict(np.load(tmp / f"{name}_fits.npz"))
    assert len(fits) == 124
    data = np.load(cache / "states.npz")
    model, tok = load(str(cache / tag))
    ids = mx.array(data["ids"])
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )
    last = model.model.layers[-1]
    edit = Override(last.self_attn.o_proj)
    items = (
        json.loads((cache / "questions.json").read_text())
        + json.loads((tmp / "items.json").read_text())["fresh"]
    )
    result = [[] for _ in range(31)]
    for i, it in enumerate(items):
        q = (
            it["q"]
            + "\n"
            + "\n".join(k + ". " + v for k, v in zip("ABCDEFGHIJ", it["choices"]))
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
        a = model.model.embed_tokens(tokens)
        mask = create_attention_mask(a, None)
        for layer in model.model.layers[:-1]:
            a = layer(a, mask, None)
        mx.eval(a)

        def forward(change):
            edit.change = change
            last.self_attn.o_proj = edit
            try:
                y = last(a, mask, None)
                logits = project(model.model.norm(y[:, -1, :]))[:, ids].astype(
                    mx.float32
                )
                mx.eval(logits)
                return np.array(logits)[0].astype(float)
            finally:
                last.self_attn.o_proj = edit.proj

        orig = forward(None)
        if i < 70:
            np.testing.assert_array_equal(orig, data["base"][i])
        else:
            np.testing.assert_array_equal(
                orig,
                np.array(
                    project(model.model.norm(last(a, mask, None)[:, -1, :]))[
                        :, ids
                    ].astype(mx.float32)
                )[0],
            )
        p = orig - np.logaddexp.reduce(orig)
        memo = {}
        for j in range(31):
            if i not in fits[str(j) + "test"]:
                continue
            h = int(fits[str(j) + "head"])
            out = dict(index=i, head=h, subject=it.get("subject", "validation"))
            for k in ["zero", "mean", "learned"]:
                v = (
                    fits[str(j) + k]
                    if k != "zero"
                    else np.zeros_like(fits[str(j) + "mean"])
                )
                key = h, v.tobytes()
                if key not in memo:
                    y = forward((h, v))
                    memo[key] = float(np.exp(p) @ (p - y + np.logaddexp.reduce(y)))
                out[k] = memo[key]
            result[j].append(out)
        if i % 10 == 9:
            print(name, i + 1, flush=True)
    assert [len(r) for r in result] == [50] * 30 + [30]
    Path("native_" + name + ".json").write_text(
        json.dumps(result, allow_nan=False, indent=1)
    )


if __name__ == "__main__":
    m = Path(sys.argv[1])
    run(m / "small" if sys.argv[3] == "1.7b" else m, Path(sys.argv[2]), sys.argv[3])
