"""N1 (issue #2): the pre-projection head intervention on architectures
outside the GPT-2 family.

Unlike `test_ablation_semantics.py`, these load the real pretrained
weights, so the layer count, head count, head_dim and module layout under
test are exactly the ones the full pipeline will use. Weights load as
float32 with the default attention implementation, matching
`ModelLoader` on CPU. Each class loads its model in `setUpClass` and
frees it in `tearDownClass`, so at most one model is in memory at a time.

What each class checks, at three heads of one middle layer:
  * the adapter returns the documented (attention, output projection) pair;
  * the pre-projection hook zeroes the target head's slice of the
    projection input and leaves every other slice bit-identical;
  * slice h really is query head h: perturbing only head h's query
    weights changes only slice h of the projection input;
  * the intervention changes the logits, and removing it restores them
    exactly;
  * the naive post-projection hook leaves the projection input untouched.
"""

import gc
import unittest

import torch
from transformers import AutoModelForCausalLM

from src.ablation import (
    ValidatedHeadAblator,
    _head_ablation_pre_hook,
    _naive_post_projection_hook,
    attention_modules,
    register_head_intervention,
)

# Fixed token ids (valid in both vocabularies) so no tokenizer is needed.
IDS = torch.tensor([[464, 3290, 286, 4881, 318, 6342, 13, 383, 3139, 286]])


class _PretrainedAdapterChecks:
    """Mixin, not a TestCase, so unittest does not collect it on its own."""

    MODEL_ID = None
    NUM_LAYERS = NUM_HEADS = NUM_KV_HEADS = None
    LAYER = None

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = AutoModelForCausalLM.from_pretrained(
            cls.MODEL_ID, dtype=torch.float32).eval()
        cfg = cls.model.config
        cls.head_dim = cfg.hidden_size // cfg.num_attention_heads
        cls.heads = (0, cfg.num_attention_heads // 2, cfg.num_attention_heads - 1)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        gc.collect()

    # Per-architecture hooks for the subclasses.
    def expected_modules(self, layer):
        raise NotImplementedError

    def query_rows(self, layer, head):
        """(weight parameter, row slice) holding `head`'s query projection."""
        raise NotImplementedError

    # Helpers.
    def out_proj(self):
        return attention_modules(self.model, self.LAYER)[1]

    def forward_capture(self, pre_hook=None, attn_hook=None):
        """Logits plus what the output projection received at LAYER. The
        capture hook is registered after `pre_hook`, so it sees the input
        as modified by the intervention under test."""
        attn, out_proj = attention_modules(self.model, self.LAYER)
        seen, handles = {}, []
        if pre_hook is not None:
            handles.append(out_proj.register_forward_pre_hook(pre_hook))
        if attn_hook is not None:
            handles.append(attn.register_forward_hook(attn_hook))
        handles.append(out_proj.register_forward_pre_hook(
            lambda m, inputs: seen.setdefault("x", inputs[0].detach().clone())))
        try:
            with torch.no_grad():
                logits = self.model(IDS).logits.clone()
        finally:
            for h in handles:
                h.remove()
        return seen["x"], logits

    def changed_slices(self, a, b):
        n = self.model.config.num_attention_heads
        return [h for h in range(n)
                if not torch.equal(a[..., h * self.head_dim:(h + 1) * self.head_dim],
                                   b[..., h * self.head_dim:(h + 1) * self.head_dim])]

    # Tests.
    def test_config_head_counts(self):
        cfg = self.model.config
        self.assertEqual(cfg.num_hidden_layers, self.NUM_LAYERS)
        self.assertEqual(cfg.num_attention_heads, self.NUM_HEADS)
        self.assertEqual(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads),
                         self.NUM_KV_HEADS)

    def test_adapter_returns_the_documented_modules(self):
        attn, out_proj = attention_modules(self.model, self.LAYER)
        exp_attn, exp_proj = self.expected_modules(self.LAYER)
        self.assertIs(attn, exp_attn)
        self.assertIs(out_proj, exp_proj)
        # One head_dim-wide slice per query head.
        self.assertEqual(out_proj.in_features, self.NUM_HEADS * self.head_dim)

    def test_preprojection_hook_changes_only_the_target_head_slice(self):
        clean, _ = self.forward_capture()
        for head in self.heads:
            with self.subTest(head=head):
                ablated, _ = self.forward_capture(pre_hook=_head_ablation_pre_hook(head, self.NUM_HEADS))
                start, end = head * self.head_dim, (head + 1) * self.head_dim
                self.assertTrue(torch.all(ablated[..., start:end] == 0))
                self.assertTrue(torch.equal(ablated[..., :start], clean[..., :start]))
                self.assertTrue(torch.equal(ablated[..., end:], clean[..., end:]))
                # Guard against a vacuous pass if the slice were already zero.
                self.assertFalse(torch.all(clean[..., start:end] == 0))

    def test_slice_h_is_query_head_h(self):
        """Perturbing only head h's query weights moves only slice h, so the
        slice the hook zeroes is that head's output and nobody else's."""
        clean, _ = self.forward_capture()
        gen = torch.Generator().manual_seed(0)
        for head in self.heads:
            with self.subTest(head=head):
                weight, rows = self.query_rows(self.LAYER, head)
                saved = weight.data[rows].clone()
                weight.data[rows] += torch.randn(saved.shape, generator=gen)
                try:
                    perturbed, _ = self.forward_capture()
                finally:
                    weight.data[rows] = saved
                self.assertEqual(self.changed_slices(clean, perturbed), [head])
        restored, _ = self.forward_capture()
        self.assertTrue(torch.equal(clean, restored))

    def test_intervention_changes_logits_and_removal_restores_them(self):
        _, baseline = self.forward_capture()
        for head in self.heads:
            with self.subTest(head=head):
                handle = register_head_intervention(self.model, self.LAYER, head, "zero")
                try:
                    _, ablated = self.forward_capture()
                finally:
                    handle.remove()
                self.assertFalse(torch.equal(baseline, ablated))
        _, after = self.forward_capture()
        self.assertTrue(torch.equal(baseline, after))

    def test_ablator_registers_each_method_at_its_documented_module(self):
        attn, out_proj = self.expected_modules(self.LAYER)
        ablator = ValidatedHeadAblator(self.model, tokenizer=None, device="cpu")
        handle = ablator._register(self.LAYER, 0, "head_ablation")
        try:
            self.assertIn(handle.id, out_proj._forward_pre_hooks)
        finally:
            handle.remove()
        handle = ablator._register(self.LAYER, 0, "naive_post_projection")
        try:
            self.assertIn(handle.id, attn._forward_hooks)
        finally:
            handle.remove()

    def test_naive_hook_changes_logits_but_not_the_projection_input(self):
        clean, clean_logits = self.forward_capture()
        during, naive_logits = self.forward_capture(
            attn_hook=_naive_post_projection_hook(self.heads[1], self.NUM_HEADS))
        self.assertTrue(torch.equal(clean, during))
        self.assertFalse(torch.equal(clean_logits, naive_logits))


class PythiaAdapterTests(_PretrainedAdapterChecks, unittest.TestCase):
    """GPT-NeoX: `gpt_neox.layers[l].attention` / `.dense`; full multi-head
    attention with a fused, per-head-interleaved query_key_value."""

    MODEL_ID = "EleutherAI/pythia-410m"
    NUM_LAYERS, NUM_HEADS, NUM_KV_HEADS = 24, 16, 16
    LAYER = 12

    def expected_modules(self, layer):
        attn = self.model.gpt_neox.layers[layer].attention
        return attn, attn.dense

    def query_rows(self, layer, head):
        # query_key_value's output is viewed as [.., num_heads, 3 * head_dim]
        # and chunked into q, k, v, so head h's query is the first head_dim
        # rows of its 3 * head_dim block.
        qkv = self.model.gpt_neox.layers[layer].attention.query_key_value
        start = head * 3 * self.head_dim
        return qkv.weight, slice(start, start + self.head_dim)


class SmolLM2AdapterTests(_PretrainedAdapterChecks, unittest.TestCase):
    """Llama: `model.layers[l].self_attn` / `.o_proj`; grouped-query
    attention with 15 query heads sharing 5 key/value heads."""

    MODEL_ID = "HuggingFaceTB/SmolLM2-360M"
    NUM_LAYERS, NUM_HEADS, NUM_KV_HEADS = 32, 15, 5
    LAYER = 16

    def expected_modules(self, layer):
        attn = self.model.model.layers[layer].self_attn
        return attn, attn.o_proj

    def query_rows(self, layer, head):
        q_proj = self.model.model.layers[layer].self_attn.q_proj
        return q_proj.weight, slice(head * self.head_dim, (head + 1) * self.head_dim)

    def test_value_head_is_shared_by_its_query_group(self):
        """Grouped-query check on the loaded weights: perturbing KV head g's
        value projection moves the slices of all query heads in group g
        (3 of them here), not one. So the projection input has one slice
        per query head, and a k/v slice is not a single-head intervention."""
        clean, _ = self.forward_capture()
        group = self.NUM_HEADS // self.NUM_KV_HEADS
        v_proj = self.model.model.layers[self.LAYER].self_attn.v_proj
        kv = 1
        rows = slice(kv * self.head_dim, (kv + 1) * self.head_dim)
        saved = v_proj.weight.data[rows].clone()
        v_proj.weight.data[rows] += torch.randn(saved.shape, generator=torch.Generator().manual_seed(0))
        try:
            perturbed, _ = self.forward_capture()
        finally:
            v_proj.weight.data[rows] = saved
        self.assertEqual(self.changed_slices(clean, perturbed),
                         list(range(kv * group, (kv + 1) * group)))


if __name__ == "__main__":
    unittest.main()
