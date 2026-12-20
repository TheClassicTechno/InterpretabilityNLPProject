"""Tests for the helpers of scripts/run_qwen_sequence_control.py.

Structural checks on a tiny randomly initialised GPT-2 (no pretrained
weights, nothing is measured): the restricted sweep equals the existing
all-heads sweep, the selection rule matches the saved candidates, and the
script refuses outputs it must not write.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import run_qwen_sequence_control as script  # noqa: E402


def tiny_ablator():
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel
    from src.ablation import ValidatedHeadAblator
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel(GPT2Config(n_positions=32, n_embd=32, n_layer=2, n_head=4)).eval()
    return ValidatedHeadAblator(model, tok, "cpu")


class TestHeadEffects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ablator = tiny_ablator()
        cls.qs = ["A B C D . E F G", "dog cat sun moon . dog cat sun"]
        cls.ans = [" H", " moon"]
        cls.means = cls.ablator.compute_head_means(cls.qs, cls.ans)
        cls.all_heads = [(l, h) for l in range(2) for h in range(4)]

    def test_all_heads_equals_compute_all_head_effects(self):
        for method, means in (("head_ablation", None), ("mean_ablation", self.means)):
            expected = self.ablator.compute_all_head_effects(self.qs, self.ans, method, means)
            got = script.head_effects(self.ablator, self.qs, self.ans, self.all_heads, method, means)
            self.assertEqual(got[0], expected[0])
            self.assertEqual(got[1], expected[1])
            self.assertEqual(list(got[1]), list(expected[1]))  # same head order

    def test_subset_returns_only_the_requested_heads_and_removes_hooks(self):
        heads = [(1, 3), (0, 0)]
        base, eff = script.head_effects(self.ablator, self.qs, self.ans, heads, "head_ablation")
        self.assertEqual(list(eff), heads)
        full = self.ablator.compute_all_head_effects(self.qs, self.ans, "head_ablation")
        for h in heads:
            self.assertEqual(eff[h], full[1][h])
        after, _ = script.head_effects(self.ablator, self.qs, self.ans, [], "head_ablation")
        self.assertEqual(after, base)  # no hook left behind


class TestSelectionAndConfig(unittest.TestCase):
    def test_selection_rule_reproduces_saved_qwen_candidates(self):
        saved = json.loads(script.SAVED_FILE.read_text())
        for block in (saved["rq2_candidate_vs_controls"], saved["mean_ablation"]["rq2_candidate_vs_controls"]):
            got = script.top_k_heads(script.parse_head_dict(block["per_head_delta_discovery"]))
            self.assertEqual(got, [tuple(h) for h in block["candidate_heads"]])

    def test_smoke_heads_are_not_saved_candidates(self):
        saved = json.loads(script.SAVED_FILE.read_text())
        cands = {tuple(h) for h in saved["rq2_candidate_vs_controls"]["candidate_heads"]}
        cands |= {tuple(h) for h in saved["mean_ablation"]["rq2_candidate_vs_controls"]["candidate_heads"]}
        self.assertFalse(set(script.SMOKE_HEADS) & cands)
        self.assertEqual(len(script.SMOKE_HEADS), 2)
        self.assertEqual(script.SMOKE_N_EXAMPLES, 4)

    def test_reuses_the_paper_constants(self):
        self.assertEqual((script.TOP_K, script.N_CONTROL_DRAWS, script.CONTROL_SAMPLING_SEED), (5, 1000, 42))
        self.assertEqual(script.DEFAULT_OUTPUT.name, "qwen2.5-1.5b-instruct_sequence_control.json")
        self.assertEqual(script.DEFAULT_OUTPUT.parent, script.RESULTS_DIR)

    def test_forward_pass_count(self):
        passes = script.forward_passes_in_full_run(336)
        self.assertEqual(passes["sequence_92_sweeps"], 674)
        self.assertEqual(sum(passes.values()), 2 + 1 + 12 + 2 + 674)


class TestSanityTolerance(unittest.TestCase):
    def test_uses_the_camera_ready_tolerance(self):
        from scripts.run_camera_ready_robustness import SANITY_TOL
        self.assertIs(script.SANITY_TOL, SANITY_TOL)
        self.assertEqual(script.SANITY_TOL, 1e-4)

    def test_passes_at_or_below_1e_4(self):
        record = {}
        script.check("a", 0.0, record)
        script.check("b", 1e-4, record)
        self.assertEqual(record, {"a": 0.0, "b": 1e-4})  # recorded, nothing flagged

    def test_stops_above_1e_4(self):
        for dev in (1.01e-4, 5e-4, 1e-3, 1.0):  # 1e-4 < dev <= 1e-3 used to be flagged, not stopped
            with self.assertRaises(SystemExit):
                script.check("x", dev, {})

    def test_no_flag_tolerance_remains(self):
        self.assertFalse(hasattr(script, "SANITY_FLAG_TOL"))
        self.assertFalse(hasattr(script, "SANITY_ABORT_TOL"))


class TestOutputGuards(unittest.TestCase):
    def test_refuses_an_existing_output(self):
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            with self.assertRaises(SystemExit):
                script.run(Path(f.name), smoke=True)

    def test_smoke_refuses_a_path_inside_the_repo(self):
        with self.assertRaises(SystemExit):
            script.run(script.REPO / "smoke_should_not_exist.json", smoke=True)
        self.assertFalse((script.REPO / "smoke_should_not_exist.json").exists())


if __name__ == "__main__":
    unittest.main()
