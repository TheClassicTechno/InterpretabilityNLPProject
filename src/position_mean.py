"""Position-conditioned mean ablation (pre-specification J3).

A different intervention from mean ablation: head h's slice of the output
projection's input is replaced, at each token position t, by the head's mean
output AT position t over a reference set of equal-length prompts. It keeps
the head's average per-position contribution and removes only
example-specific information.
"""

from typing import Dict, List

import torch

from src.ablation import attention_modules


@torch.no_grad()
def compute_position_means(model, tokenizer, questions: List[str], answers: List[str], device="cpu"
                           ) -> Dict[int, torch.Tensor]:
    """{layer: tensor[seq_len, hidden]}: the mean of the output projection's
    input at each position over the reference examples. All examples must
    have the same token length (no padding), otherwise position t would mean
    different things in different examples."""
    from src.metrics import _build_batch

    input_ids, attention_mask, _ = _build_batch(tokenizer, questions, answers, device)
    if not bool(attention_mask.all()):
        raise ValueError("position-conditioned means need equal-length examples (found padding)")
    means: Dict[int, torch.Tensor] = {}
    handles = []

    def make_capture(layer_idx):
        def capture(module, inputs):
            means[layer_idx] = inputs[0].mean(dim=0).detach().clone()  # [seq, hidden]
        return capture

    for layer_idx in range(model.config.num_hidden_layers):
        _, out_proj = attention_modules(model, layer_idx)
        handles.append(out_proj.register_forward_pre_hook(make_capture(layer_idx)))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
    return means


def _position_mean_pre_hook(head_idx, num_heads, pos_mean):
    """pos_mean: [seq, hidden] for this layer; head h's slice is overwritten
    position by position. The batch must have the reference length."""

    def hook(module, inputs):
        x = inputs[0]
        if x.shape[1] != pos_mean.shape[0]:
            raise ValueError(f"sequence length {x.shape[1]} != reference length {pos_mean.shape[0]}")
        head_dim = x.shape[-1] // num_heads
        s, e = head_idx * head_dim, (head_idx + 1) * head_dim
        x = x.clone()
        x[..., s:e] = pos_mean[:, s:e].to(dtype=x.dtype, device=x.device).unsqueeze(0)
        return (x,) + tuple(inputs[1:])

    return hook


def register_position_mean(model, layer_idx, head_idx, pos_means):
    _, out_proj = attention_modules(model, layer_idx)
    fn = _position_mean_pre_hook(head_idx, model.config.num_attention_heads, pos_means[layer_idx])
    return out_proj.register_forward_pre_hook(fn)


@torch.no_grad()
def all_head_effects_position_mean(model, tokenizer, questions, answers, pos_means, device="cpu"):
    """(baseline per-example log-probs, {(layer, head): ablated per-example log-probs})."""
    from src.metrics import logprob_of_continuation_batch

    base = logprob_of_continuation_batch(model, tokenizer, questions, answers, device)
    effects = {}
    for layer in range(model.config.num_hidden_layers):
        for head in range(model.config.num_attention_heads):
            handle = register_position_mean(model, layer, head, pos_means)
            try:
                effects[(layer, head)] = logprob_of_continuation_batch(model, tokenizer, questions, answers, device)
            finally:
                handle.remove()
    return base, effects


def length_groups(tokenizer, questions, answers):
    """{token length of question+answer: [example indices]} (generation order kept)."""
    groups: Dict[int, List[int]] = {}
    for i, (q, a) in enumerate(zip(questions, answers)):
        groups.setdefault(len(tokenizer(q + a)["input_ids"]), []).append(i)
    return groups


@torch.no_grad()
def grouped_position_mean_effects(model, tokenizer, questions, answers, ref_idx, eval_idx,
                                  min_ref: int = 10, device="cpu"):
    """Role-conditioned mean ablation (J3, amendment 1). Means are computed
    per token-length group from `ref_idx`; each example in `eval_idx` is
    ablated with its own group's means. Groups with fewer than `min_ref`
    reference examples are excluded. Returns (kept_eval_idx, baseline,
    effects) with per-example lists aligned to kept_eval_idx."""
    groups = length_groups(tokenizer, questions, answers)
    ref_set, eval_set = set(ref_idx), set(eval_idx)
    kept, base_all, eff_all = [], [], {}
    for length in sorted(groups):
        ref = [i for i in groups[length] if i in ref_set]
        ev = [i for i in groups[length] if i in eval_set]
        if len(ref) < min_ref or not ev:
            continue
        means = compute_position_means(model, tokenizer, [questions[i] for i in ref],
                                       [answers[i] for i in ref], device)
        base, eff = all_head_effects_position_mean(model, tokenizer, [questions[i] for i in ev],
                                                   [answers[i] for i in ev], means, device)
        kept.extend(ev)
        base_all.extend(base)
        for k, v in eff.items():
            eff_all.setdefault(k, []).extend(v)
    return kept, base_all, eff_all
