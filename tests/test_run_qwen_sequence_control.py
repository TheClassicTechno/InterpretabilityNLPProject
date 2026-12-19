"""Tests for the helpers of scripts/run_qwen_sequence_control.py.

Structural checks on a tiny randomly initialised GPT-2 (no pretrained
weights, nothing is measured): the restricted sweep equals the existing
all-heads sweep, the selection rule matches the saved candidates, and the
script refuses outputs it must not write. Amendment 1 (2026-12-19): joint
top-5 ablation, the +/-10-point exact-match margin, layer-matched draws and
the new output path.
"""
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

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

    def test_output_is_under_revision_not_neurips(self):  # Amendment 1, item 3
        self.assertEqual(script.DEFAULT_OUTPUT,
                         script.REPO / "revision" / "experiment_results"
                         / "qwen2.5-1.5b-instruct_sequence_control_task1.json")
        self.assertEqual(script.SAVED_FILE.parent, script.REPO / "neurips" / "experiment_results")

    def test_forward_pass_count(self):
        passes = script.forward_passes_in_full_run(336)
        self.assertEqual(passes["sequence_92_sweeps"], 674)
        self.assertEqual(passes["copying_200_joint_zero_exact_match"], 1)
        self.assertEqual(passes["sequence_92_joint_zero_exact_match"], 1)
        self.assertEqual(sum(passes.values()), 2 + 1 + 12 + 2 + 674 + 1 + 1)


class TestJointAblation(unittest.TestCase):
    """Amendment 1, item 1: the top-5 heads are ablated together."""

    @classmethod
    def setUpClass(cls):
        cls.ablator = tiny_ablator()
        cls.qs = ["A B C D . E F G", "dog cat sun moon . dog cat sun"]
        cls.ans = [" H", " moon"]
        cls.means = cls.ablator.compute_head_means(cls.qs, cls.ans)

    def logprob(self):
        from src.metrics import logprob_of_continuation_batch
        return logprob_of_continuation_batch(self.ablator.model, self.ablator.tokenizer, self.qs, self.ans, "cpu")

    def test_one_head_equals_the_single_head_ablation(self):
        for method, means in (("head_ablation", None), ("mean_ablation", self.means)):
            _, single = script.head_effects(self.ablator, self.qs, self.ans, [(1, 2)], method, means)
            with script.joint_ablation(self.ablator, [(1, 2)], method, means):
                self.assertEqual(self.logprob(), single[(1, 2)])

    def test_heads_are_ablated_together(self):
        heads = [(0, 1), (0, 3), (1, 0)]
        _, single = script.head_effects(self.ablator, self.qs, self.ans, heads, "head_ablation")
        with script.joint_ablation(self.ablator, heads, "head_ablation"):
            joint = self.logprob()
        for h in heads:
            self.assertNotEqual(joint, single[h])

    def test_joint_zero_ablation_equals_zeroing_the_slices_by_hand(self):
        from src.ablation import attention_modules
        heads = [(0, 1), (0, 3), (1, 0)]
        head_dim = 32 // 4

        def hand_hook(hs):
            def hook(module, inputs):
                x = inputs[0].clone()
                for h in hs:
                    x[..., h * head_dim:(h + 1) * head_dim] = 0
                return (x,) + tuple(inputs[1:])
            return hook

        handles = [attention_modules(self.ablator.model, layer)[1].register_forward_pre_hook(
            hand_hook([h for l, h in heads if l == layer])) for layer in (0, 1)]
        try:
            expected = self.logprob()
        finally:
            for handle in handles:
                handle.remove()
        with script.joint_ablation(self.ablator, heads, "head_ablation"):
            self.assertEqual(self.logprob(), expected)

    def test_hooks_are_removed_even_on_error(self):
        before = self.logprob()
        with self.assertRaises(RuntimeError):
            with script.joint_ablation(self.ablator, [(0, 0), (1, 1)], "head_ablation"):
                raise RuntimeError("boom")
        self.assertEqual(self.logprob(), before)

    def test_exact_match_helper_restores_the_model(self):
        from src.metrics import teacher_forced_exact_match_batch
        before = teacher_forced_exact_match_batch(self.ablator.model, self.ablator.tokenizer, self.qs, self.ans, "cpu")
        got = script.joint_ablation_exact_match(self.ablator, self.qs, self.ans, [(0, 0), (1, 1)])
        self.assertEqual(len(got), 2)
        after = teacher_forced_exact_match_batch(self.ablator.model, self.ablator.tokenizer, self.qs, self.ans, "cpu")
        self.assertEqual(after, before)


class TestExactMatchMargin(unittest.TestCase):
    """Amendment 1, item 1: drops in percentage points, unablated minus
    ablated; 'about the same' iff they differ by at most 10 points."""

    def test_margin_is_10_points(self):
        self.assertEqual(script.EM_MARGIN_PP, 10)

    def test_drop_in_points_is_exact(self):
        self.assertEqual(script.exact_match_drop_pp([True] * 198 + [False] * 2, [True] * 120 + [False] * 80),
                         Fraction(39))
        self.assertEqual(script.exact_match_drop_pp([True] * 84 + [False] * 8, [True] * 68 + [False] * 24),
                         Fraction(1600, 92))
        self.assertEqual(script.exact_match_drop_pp([False, True], [True, True]), Fraction(-50))  # can be negative

    def test_drop_rejects_mismatched_or_empty_lists(self):
        with self.assertRaises(ValueError):
            script.exact_match_drop_pp([True, True], [True])
        with self.assertRaises(ValueError):
            script.exact_match_drop_pp([], [])

    def test_classification_boundaries(self):
        c = script.compare_drops
        self.assertEqual(c(Fraction(39), Fraction(29)), "about the same")   # smaller by exactly 10
        self.assertEqual(c(Fraction(39), Fraction(49)), "about the same")   # larger by exactly 10
        self.assertEqual(c(Fraction(39), Fraction(39)), "about the same")
        self.assertEqual(c(Fraction(39), Fraction(28.5)), "less")           # smaller by more than 10
        self.assertEqual(c(Fraction(39), Fraction(1600, 92)), "less")       # the predicted sizes: 39 vs 17.4
        self.assertEqual(c(Fraction(39), Fraction(49.5)), "more")           # larger by more than 10

    def test_boundary_is_exact_not_floating_point(self):
        # 100 * 23/92 - 100 * 3/200 is not exactly 10 in floats; the classification must use exact arithmetic
        seq = Fraction(100 * 23, 92)
        cop = seq - 10
        self.assertEqual(script.compare_drops(cop, seq), "about the same")


class TestLayerMatchedDraws(unittest.TestCase):
    """Amendment 1, item 2, with Amendment 1a: 1,000 layer-matched draws, seed 43
    (CONTROL_SAMPLING_SEED + 1, as in scripts/run_neurips_experiments.py)."""

    def test_seed_and_procedure(self):
        from src.controls import sample_layer_matched_head_sets
        self.assertEqual(script.LAYER_MATCHED_SEED, 43)
        self.assertEqual(script.LAYER_MATCHED_SEED, script.CONTROL_SAMPLING_SEED + 1)
        saved = json.loads(script.SAVED_FILE.read_text())
        cands = [tuple(h) for h in saved["rq2_candidate_vs_controls"]["candidate_heads"]]
        draws = script.layer_matched_draws(cands, 12)
        self.assertEqual(len(draws), 1000)
        self.assertEqual(draws, sample_layer_matched_head_sets(cands, 12, 1000, seed=43))
        for d in draws:
            self.assertEqual(sorted(l for l, _ in d), sorted(l for l, _ in cands))
            self.assertFalse(set(d) & set(cands))

    def test_reported_next_to_random_draws(self):
        target = {(0, 0): 1.0, (0, 1): 0.2, (1, 0): 0.9, (1, 1): 0.1}
        control = {(0, 0): 0.5, (0, 1): 0.0, (1, 0): 0.4, (1, 1): 0.3}
        cands = [(0, 0), (1, 0)]
        block = script.specificity_blocks(target, control, cands, [[(0, 1), (1, 1)]], [[(0, 1), (1, 1)]])
        self.assertIn("layer_matched", block)
        self.assertEqual(block["layer_matched"]["n_draws"], 1)
        self.assertEqual(block["n_random_draws"], 1)
        self.assertAlmostEqual(block["candidate_control_task_delta"], 0.45)
        self.assertAlmostEqual(block["layer_matched"]["candidate_control_task_delta"], 0.45)
        self.assertEqual(block["layer_matched"]["empirical_p_candidate_control_delta_ge_random"], 0.5)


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
    """Every guard must fire before the model loads. ModelLoader is patched to
    fail at once, so a missing guard fails the test instead of loading Qwen."""

    def run_guarded(self, path, smoke):
        with mock.patch.object(script, "ModelLoader", side_effect=AssertionError("guard did not fire: model load")):
            with self.assertRaises(SystemExit):
                script.run(path, smoke=smoke)

    def test_refuses_an_existing_output(self):
        with tempfile.NamedTemporaryFile(suffix=".json") as f:
            self.run_guarded(Path(f.name), smoke=True)
            self.run_guarded(Path(f.name), smoke=False)

    def test_refuses_neurips_experiment_results(self):  # read-only (Amendment 1, item 3)
        for name in ("should_not_exist.json", "sub/should_not_exist.json"):
            target = script.REPO / "neurips" / "experiment_results" / name
            self.run_guarded(target, smoke=False)
            self.assertFalse(target.exists())

    def test_smoke_refuses_a_path_inside_the_repo(self):
        self.run_guarded(script.REPO / "smoke_should_not_exist.json", smoke=True)
        self.assertFalse((script.REPO / "smoke_should_not_exist.json").exists())


if __name__ == "__main__":
    unittest.main()
