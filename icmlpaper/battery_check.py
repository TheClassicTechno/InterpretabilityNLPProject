"""Validate complete battery inputs before generating any battery table."""


def validate(model, data):
    layers = {"gpt2":12, "distilgpt2":6, "qwen2.5-1.5b-instruct":28}[model]
    expected = {f"{i}_{j}" for i in range(layers) for j in range(12)}
    keys = {"a","b","b-mean","c_eager","c_sdpa","e_hook_z","e_hook_attn_out"}
    keys.update(f"b-resample_seed{i}" for i in (2,3,4))
    if layers == 28:
        keys.update(("d_k","d_v"))
    for key in keys:
        cell = data["implementations"].get(key,{})
        if (set(cell.get("per_layer_head",{})) != expected or
                cell["summary"]["n_nonfinite"] or not data["table"].get(key)):
            raise ValueError(f"Incomplete results for {model} {key}")
