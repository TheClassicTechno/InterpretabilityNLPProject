"""Repeat held-out interventions at the full sequence shape, one item per forward."""

from capture import *


def run(path):
    model, tok = load(path)
    project = (
        model.model.embed_tokens.as_linear
        if model.args.tie_word_embeddings
        else model.lm_head
    )
    layer = model.model.layers[-1]
    proj = layer.self_attn.o_proj
    v = np.load("fitted.npz")
    states = np.load("states.npz")
    ids = mx.array(states["ids"])
    order = v["order"][20:]
    h, j = map(int, v["heads"])
    width = states["z"].shape[-1] // layer.num_attention_heads

    class Edit(Tap):
        def __call__(self, z):
            for ix, val in self.edits:
                start = ix * width
                x = mx.concatenate(
                    [
                        z[:, -1, :start],
                        mx.array(val).astype(z.dtype)[None, :],
                        z[:, -1, start + width :],
                    ],
                    axis=-1,
                )
                z = mx.concatenate([z[:, :-1, :], x[:, None, :]], axis=1)
            return self.proj(z)

    edit = Edit(proj)
    questions = json.load(open("questions.json"))
    results = {}
    labels = []
    for n, i in enumerate(order):
        item = questions[i]
        labels.append(item["answer"])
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
        a = model.model.embed_tokens(tokens)
        mask = create_attention_mask(a, None)
        for block in model.model.layers[:-1]:
            a = block(a, mask, None)
        zero = np.zeros(width)
        donor = states["z"][order[n - 1], h * width : (h + 1) * width]
        for key, changes in dict(
            intact=[],
            zero=[(h, zero)],
            mean=[(h, v["mean"])],
            learned=[(h, v["learned"])],
            other=[(j, zero)],
            joint=[(h, zero), (j, zero)],
            resample=[(h, donor)],
        ).items():
            try:
                edit.edits = changes
                layer.self_attn.o_proj = edit
                y = layer(a, mask, None)
                logits = project(model.model.norm(y[:, -1, :]))[:, ids].astype(
                    mx.float32
                )
                mx.eval(logits)
                if key == "intact":
                    np.testing.assert_array_equal(
                        np.array(logits)[0], states["base"][i]
                    )
                results.setdefault(key, []).append(
                    np.array(logits - mx.logsumexp(logits, axis=1, keepdims=True))[0]
                )
            finally:
                layer.self_attn.o_proj = proj
    base = np.stack(results["intact"])
    stats = {}
    effects = {}
    for key, data in results.items():
        x = np.stack(data)
        effects[key] = (base - x)[np.arange(50), labels]
        stats[key] = dict(
            correct=int((x.argmax(1) == labels).sum()),
            kl=float(np.mean(np.sum(np.exp(base) * (base - x), axis=1))),
            drop=float(effects[key].mean()),
        )
    for key, d in [
        ("interaction", effects["joint"] - effects["other"] - effects["zero"]),
        ("learned_vs_mean", effects["learned"] - effects["mean"]),
    ]:
        stats[key] = [float(d.mean())] + np.percentile(
            np.random.default_rng(20261218).choice(d, (10000, 50)).mean(axis=1),
            [2.5, 97.5],
        ).tolist()
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(sys.argv[1])
