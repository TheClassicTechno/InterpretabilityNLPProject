"""No pretrained weights or empirical results needed for grouped-query checks."""
import unittest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from scripts.run_silent_failure_battery import (
    QWEN, configurations, evaluate_predictions, read_hf, register_hf, check_head,
)


class GroupedQuery(unittest.TestCase):
    def test_group_boundaries_and_hook_cleanup(self):
        torch.manual_seed(4)
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=96, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=12, num_key_value_heads=2,
            attn_implementation="eager")).eval()
        ids = torch.tensor([[1, 4, 6, 12, 7]])
        mask = torch.ones_like(ids)
        clean = read_hf(model, ids, mask, 1)
        for impl in ("d_k", "d_v"):
            for head in (0, 5, 6, 11):
                with register_hf(model, impl, 1, head, {}):
                    abl = read_hf(model, ids, mask, 1)
                delta = (abl.z[1] - clean.z[1]).abs().reshape(-1, 12, 8).amax((0, 2))
                offset = 6 * (head // 6)
                self.assertEqual(delta.nonzero().flatten().tolist(), list(range(offset, offset + 6)))
                result = check_head(model, clean, abl, torch.zeros(8), 1, head)
                self.assertFalse(result["T1"])
                self.assertEqual(result["n_heads_z_changed"], 6)
                self.assertEqual(result["n_other_heads_z_changed"], 5)
        torch.testing.assert_close(clean.z[1], read_hf(model, ids, mask, 1).z[1])

    def test_scope_and_completeness(self):
        for name in ("d_k", "d_v"):
            self.assertIn(name, [c["impl"] for c in configurations(QWEN)])
            self.assertNotIn(name, [c["impl"] for c in configurations("gpt2")])
        cells = {k: {"summary": {"n_layer_head": 336, "n_nonfinite": 0,
                  "median_heads_z_changed": 6, "check_pass": {"T1": False},
                  "n_failing": {"T1": 336}}} for k in ("d_k", "d_v")}
        self.assertTrue(evaluate_predictions(QWEN, cells)["P3"]["held"])
        cells["d_v"]["summary"]["median_heads_z_changed"] = 5
        self.assertFalse(evaluate_predictions(QWEN, cells)["P3"]["held"])
        cells["d_v"]["summary"]["n_layer_head"] = 1
        self.assertIsNone(evaluate_predictions(QWEN, cells)["P3"]["held"])
