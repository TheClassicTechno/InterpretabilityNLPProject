"""Tests for scripts/run_new_architectures.py (N1 run script).

They run on a tiny randomly initialised GPT-2 with the real GPT-2
tokenizer (cached), so no new weights are downloaded. They check:
  * a checkpointed sweep gives exactly the numbers of the existing
    `compute_all_head_effects` (zero, mean, naive) and `resample_sweep`;
  * a sweep stopped part-way resumes without redoing finished layers and
    ends with the same numbers as an uninterrupted one;
  * a checkpoint is refused for other data, another baseline, other
    reference means or another code/model fingerprint;
  * result files are never overwritten;
  * Holm correction and the frozen decision rules;
  * steps A-D run end to end, their reproduction checks pass, and a rerun
    from checkpoints gives identical results;
  * the model registry matches the pre-spec.
"""

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_new_architectures as n1  # noqa: E402
from scripts.run_resample_copying import resample_sweep  # noqa: E402
from src.ablation import (  # noqa: E402
    ValidatedHeadAblator,
    capture_out_proj_inputs,
    copying_token_signature,
    register_head_intervention,
)
from src.dataset import get_induction_tasks  # noqa: E402
from src.metrics import _build_batch  # noqa: E402

TOK = AutoTokenizer.from_pretrained("gpt2")
TOK.pad_token = TOK.eos_token
TOK.padding_side = "right"


def tiny_model(n_layer=2, n_head=4, n_embd=16, seed=0):
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=len(TOK), n_positions=32, n_embd=n_embd, n_layer=n_layer, n_head=n_head)
    return GPT2LMHeadModel(cfg).eval()


class TmpDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class CheckpointedSweepTests(TmpDir):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()
        cls.q, cls.a = get_induction_tasks(TOK, n=12, seed=0)
        cls.ablator = ValidatedHeadAblator(cls.model, TOK, "cpu")
        cls.L, cls.H = cls.model.config.n_layer, cls.model.config.n_head

    def sweep(self, d, register, q=None, a=None, **kw):
        return n1.checkpointed_sweep(self.model, TOK, "cpu", d, q or self.q, a or self.a, register,
                                     self.L, self.H, **kw)

    def reg(self, method, means=None):
        return lambda l, h: self.ablator._register(l, h, method, means)

    def test_matches_compute_all_head_effects(self):
        means = self.ablator.compute_head_means(self.q, self.a)
        for method, m in (("head_ablation", None), ("mean_ablation", means), ("naive_post_projection", None)):
            with self.subTest(method=method):
                ref_base, ref_eff = self.ablator.compute_all_head_effects(self.q, self.a, method, m)
                base, eff = self.sweep(self.tmp / method, self.reg(method, m))
                self.assertEqual(base, ref_base)
                self.assertEqual(eff, ref_eff)

    def test_resample_matches_existing_resample_sweep(self):
        q, a = get_induction_tasks(TOK, n=40, seed=0)
        sigs = [copying_token_signature(TOK, x, y) for x, y in zip(q, a)]
        common = max(set(sigs), key=sigs.count)
        idx = [i for i, s in enumerate(sigs) if s == common][:8]
        tq, ta = [q[i] for i in idx], [a[i] for i in idx]
        sq, sa = tq[1:] + tq[:1], ta[1:] + ta[:1]
        heads = [(l, h) for l in range(self.L) for h in range(self.H)]
        ref_base, ref_deltas = resample_sweep(self.model, TOK, "cpu", tq, ta, sq, sa, heads)
        s_ids, s_mask, _ = _build_batch(TOK, sq, sa, "cpu")
        source = capture_out_proj_inputs(self.model, s_ids, s_mask)
        base, eff = self.sweep(self.tmp / "res", lambda l, h: register_head_intervention(
            self.model, l, h, "resample", source=source), q=tq, a=ta)
        np.testing.assert_array_equal(base, ref_base)
        for h in heads:
            np.testing.assert_array_equal(np.asarray(base) - np.asarray(eff[h]), ref_deltas[h])

    def test_interrupted_sweep_resumes_with_identical_numbers(self):
        full_base, full_eff = self.sweep(self.tmp / "full", self.reg("head_ablation"))
        calls = []

        def crashing(l, h):
            if (l, h) == (1, 2):
                raise KeyboardInterrupt
            calls.append((l, h))
            return self.ablator._register(l, h, "head_ablation")
        with self.assertRaises(KeyboardInterrupt):
            self.sweep(self.tmp / "part", crashing)
        self.assertTrue((self.tmp / "part" / "layer_00.npy").exists())
        self.assertFalse((self.tmp / "part" / "layer_01.npy").exists())
        self.assertEqual(list((self.tmp / "part").glob("*.tmp")), [])

        calls.clear()

        def counting(l, h):
            calls.append((l, h))
            return self.ablator._register(l, h, "head_ablation")
        base, eff = self.sweep(self.tmp / "part", counting)
        self.assertEqual(calls, [(1, h) for h in range(self.H)])  # layer 0 not redone
        self.assertEqual(base, full_base)
        self.assertEqual(eff, full_eff)

    def test_checkpoint_refused_for_other_data(self):
        self.sweep(self.tmp / "s", self.reg("head_ablation"))
        q2, a2 = get_induction_tasks(TOK, n=12, seed=1)
        with self.assertRaises(n1.CheckpointMismatch):
            self.sweep(self.tmp / "s", self.reg("head_ablation"), q=q2, a=a2)

    def test_checkpoint_refused_when_baseline_differs(self):
        self.sweep(self.tmp / "s", self.reg("head_ablation"))
        meta = json.loads((self.tmp / "s" / "meta.json").read_text())
        meta["baseline"][0] += 1e-3
        (self.tmp / "s" / "meta.json").write_text(json.dumps(meta))
        with self.assertRaises(n1.CheckpointMismatch):
            self.sweep(self.tmp / "s", self.reg("head_ablation"))

    def test_checkpoint_refused_for_wrong_layer_shape(self):
        self.sweep(self.tmp / "s", self.reg("head_ablation"))
        np.save(self.tmp / "s" / "layer_00.npy", np.zeros((self.H + 1, len(self.q))))
        with self.assertRaises(n1.CheckpointMismatch):
            self.sweep(self.tmp / "s", self.reg("head_ablation"))

    def test_stable_means_are_reused_and_checked(self):
        first = n1.stable_means(self.ablator, self.tmp, "m", self.q, self.a)
        again = n1.stable_means(self.ablator, self.tmp, "m", self.q, self.a)
        for layer in first:
            self.assertTrue(torch.equal(first[layer], again[layer]))
        bad = {str(l): v.numpy() + 1e-3 for l, v in first.items()}
        np.savez(self.tmp / "m.npz", **bad)
        with self.assertRaises(n1.CheckpointMismatch):
            n1.stable_means(self.ablator, self.tmp, "m", self.q, self.a)


class FilesAndChecksTests(TmpDir):
    def test_write_result_never_overwrites(self):
        p = self.tmp / "r.json"
        n1.write_result(p, {"a": 1})
        with self.assertRaises(FileExistsError):
            n1.write_result(p, {"a": 2})
        self.assertEqual(json.loads(p.read_text()), {"a": 1})

    def test_write_result_creates_no_file_when_serialisation_fails(self):
        p = self.tmp / "r.json"
        with self.assertRaises(TypeError):
            n1.write_result(p, {"a": object()})
        self.assertFalse(p.exists())

    def test_work_dir_refuses_other_fingerprint_and_logs_sessions(self):
        fp = {"model_key": "x", "revision": "r1", "code_sha256": "c1"}
        n1.open_work_dir(self.tmp / "w", fp)
        n1.open_work_dir(self.tmp / "w", fp)
        self.assertEqual(len((self.tmp / "w" / "sessions.log").read_text().splitlines()), 2)
        for change in ({"code_sha256": "c2"}, {"revision": "r2"}):
            with self.subTest(change=change), self.assertRaises(n1.CheckpointMismatch):
                n1.open_work_dir(self.tmp / "w", {**fp, **change})

    def test_version_pin(self):
        self.assertEqual(n1.check_versions("2.8.0", "4.57.3"), n1.PINNED_VERSIONS)
        with self.assertRaises(n1.SanityError):
            n1.check_versions("2.9.0", "4.57.3")
        with self.assertRaises(n1.SanityError):
            n1.check_versions("2.8.0", "4.58.0")

    def test_sanity_comparator_flags_heads_over_tolerance(self):
        worst, bad = n1.compare_per_head({"0_0": 1.0, "0_1": 2.0002}, {"0_0": 1.0, "0_1": 2.0}, 1e-4)
        self.assertAlmostEqual(worst, 2e-4)
        self.assertEqual(bad, ["0_1"])
        self.assertEqual(n1.compare_per_head({"0_0": 1.00005}, {"0_0": 1.0}, 1e-4)[1], [])

    def test_sanity_and_checkpoint_errors_stop_the_process(self):
        self.assertTrue(issubclass(n1.SanityError, SystemExit))
        self.assertTrue(issubclass(n1.CheckpointMismatch, SystemExit))
        self.assertIn("SANITY CHECK FAILED", str(n1.SanityError("x")))

    def test_sweep_plan_and_progress(self):
        plan = n1.sweep_plan("pythia-410m")
        self.assertEqual(len(plan), 7 + 5 + 6)
        self.assertEqual(len(n1.sweep_plan("smollm2-360m")), 7 + 5 + 6 + 2)
        self.assertEqual(len({name for _, name in plan}), len(plan))
        done, total = n1.progress(self.tmp, "pythia-410m", out_dir=self.tmp)
        self.assertEqual((done, total), (0, 18 * 24))
        (self.tmp / "A_zero_discovery").mkdir()
        for l in range(3):
            (self.tmp / "A_zero_discovery" / f"layer_{l:02d}.npy").write_bytes(b"")
        (self.tmp / "pythia-410m_n1_resample_copying.json").write_text("{}")
        self.assertEqual(n1.progress(self.tmp, "pythia-410m", out_dir=self.tmp)[0], 3 + 6 * 24)

    def test_main_does_nothing_when_every_step_is_finished(self):
        for s in n1.STAGES:
            n1.output_path(self.tmp, "pythia-410m", s).write_text("{}")
        with mock.patch.object(n1, "gpt2_sanity", side_effect=AssertionError("should not run")), \
                mock.patch.object(n1, "load_model", side_effect=AssertionError("should not load")):
            n1.main(["--model", "pythia-410m", "--out-dir", str(self.tmp), "--work-dir", str(self.tmp / "w")])

    def test_registry_matches_prespec(self):
        text = (ROOT / n1.PRESPEC).read_text()
        for key, spec in n1.MODELS.items():
            with self.subTest(model=key):
                row = re.search(rf"\| `{re.escape(spec['hf_id'])}` \| `([0-9a-f]+)`.*?\| (\d+) \| (\d+) \|", text)
                self.assertIsNotNone(row)
                self.assertEqual(row.group(1), spec["revision"])
                self.assertEqual((int(row.group(2)), int(row.group(3))), (spec["num_layers"], spec["num_heads"]))
        self.assertIn("Pythia: N = 129", text)
        self.assertIn("SmolLM2: N = 37", text)
        self.assertEqual((n1.MODELS["pythia-410m"]["n_sequence"], n1.MODELS["smollm2-360m"]["n_sequence"]), (129, 37))
        self.assertFalse(n1.MODELS["pythia-410m"]["arith_rescoring"])
        self.assertTrue(n1.MODELS["smollm2-360m"]["arith_rescoring"])


def fake_model_results(p_rand, p_layer, p_spec, overlap, r, overlap_mean, zero_eff, mean_eff, p_res, res_eff):
    a = {
        "rq0_naive_vs_correct": {"top5_head_overlap": overlap, "pearson_r": r},
        "rq2_candidate_vs_controls": {
            "random_control_heldout_delta": {"empirical_p_candidate_beats_random": p_rand},
            "layer_matched_control_heldout_delta": {"empirical_p_candidate_beats_layer_matched": p_layer},
            "specificity": {"empirical_p_candidate_beats_random": p_spec}},
        "mean_ablation": {"mean_vs_zero": {"top5_overlap_with_zero_candidates": overlap_mean},
                          "zero_selected_under_mean": {"fraction_of_zero_effect_kept_under_mean": mean_eff / zero_eff}},
    }
    agree = {"pearson": 0.5, "spearman": 0.5, "top5_overlap": 1}
    c = {"primary": {"r1_zero_selected_under_resample": {"random_control": {"empirical_p": p_res}},
                     "r3_agreement": {"discovery_resample_vs_zero": agree, "discovery_resample_vs_mean": agree}},
         "r1_fraction_of_zero_effect_kept": res_eff / zero_eff}
    return {"A": a, "C": c}


class DecisionRuleTests(unittest.TestCase):
    def test_holm_two_models(self):
        self.assertEqual(n1.holm([0.01, 0.04]), [0.02, 0.04])
        self.assertEqual(n1.holm([0.03, 0.02]), [0.04, 0.04])
        self.assertEqual(n1.holm([0.6, 0.9]), [1.0, 1.0])

    def test_shortcut_verdict(self):
        self.assertEqual(n1.shortcut_verdict(2, 0.49), "generalizes")
        self.assertEqual(n1.shortcut_verdict(2, 0.5), "partial")
        self.assertEqual(n1.shortcut_verdict(3, 0.1), "partial")
        self.assertEqual(n1.shortcut_verdict(4, 0.1), "does not generalize")
        self.assertEqual(n1.shortcut_verdict(0, 0.8), "does not generalize")
        self.assertEqual(n1.shortcut_verdict(0, -0.9), "generalizes")

    def test_summary_applies_holm_and_the_frozen_rules(self):
        per = {
            # specificity p 0.06 and 0.01 -> Holm 0.06 (not established) and 0.02 (established)
            "pythia-410m": fake_model_results(0.001, 0.001, 0.06, 0, 0.1, 1, 0.4, 0.01, 0.4, 0.02),
            "smollm2-360m": fake_model_results(0.001, 0.02, 0.01, 4, 0.9, 4, 0.4, 0.35, 0.001, 0.38),
        }
        s = n1.summarize(per)
        p, q = s["per_model"]["pythia-410m"], s["per_model"]["smollm2-360m"]
        self.assertEqual(s["holm"]["arith_specificity"]["pythia-410m"]["p_holm"], 0.06)
        self.assertEqual(s["holm"]["arith_specificity"]["smollm2-360m"]["p_holm"], 0.02)
        self.assertEqual(p["shortcut_confound"]["verdict"], "generalizes")
        self.assertEqual(q["shortcut_confound"]["verdict"], "does not generalize")
        self.assertTrue(p["top5_vs_controls"]["heads_matter"])
        self.assertTrue(q["top5_vs_controls"]["heads_matter"])  # layer p 0.02 -> Holm 0.02
        self.assertFalse(p["specificity_vs_arithmetic"]["established"])
        self.assertTrue(q["specificity_vs_arithmetic"]["established"])
        # Pythia: overlap 1 <= 2, keeps 2.5% under mean, resample Holm p 0.4 -> all three conditions
        self.assertEqual(set(k for k, v in p["replacement_value"]["conditions"].items() if v),
                         set(p["replacement_value"]["conditions"]))
        self.assertTrue(p["replacement_value"]["changes_the_result"])
        # SmolLM2: overlap 4, keeps 87.5%, resample Holm p 0.002 -> no condition
        self.assertFalse(any(q["replacement_value"]["conditions"].values()))
        self.assertFalse(q["replacement_value"]["changes_the_result"])
        self.assertEqual(s["model_dependence"], {"shortcut_confound": True, "top5_vs_controls": False,
                                                 "specificity_vs_arithmetic": True, "replacement_value": True})


class EndToEndTinyTests(TmpDir):
    """Steps A-D on a tiny GPT-2 with fewer examples. Every reproduction
    check inside B, C and D must pass, and a rerun from the checkpoints must
    give the same results."""

    N_SEQ = 20

    def run_all(self, model, work):
        seq = n1.get_sequence_continuation_tasks

        def short_seq(tok):
            q, a, f = seq(tok)
            return q[:self.N_SEQ], a[:self.N_SEQ], f[:self.N_SEQ]
        spec = {"hf_id": "tiny-gpt2", "revision": "none", "num_layers": 2, "num_heads": 12,
                "n_sequence": self.N_SEQ, "arith_rescoring": True}
        with mock.patch.dict(n1.MODELS, {"tiny": spec}), mock.patch.object(n1, "N_COPY", 40), \
                mock.patch.object(n1, "N_ARITH", 30), \
                mock.patch.object(n1, "get_sequence_continuation_tasks", short_seq):
            n1.open_work_dir(work, {"model_key": "tiny"})
            ctx = n1.Ctx("tiny", model, TOK, "cpu", work, self.tmp, n1.Session(work, "pythia-410m", self.tmp))
            ctx.gpt2_sanity = {"skipped": "test"}
            a = n1.stage_a(ctx)
            return a, n1.stage_b(ctx, a), n1.stage_c(ctx, a), n1.stage_d(ctx, a)

    def test_all_steps_run_and_resume_identically(self):
        model = tiny_model(n_layer=2, n_head=12, n_embd=24, seed=1)
        first = self.run_all(model, self.tmp / "w")
        a, b, c, d = first
        self.assertEqual(len(a["rq2_candidate_vs_controls"]["candidate_heads"]), n1.TOP_K)
        self.assertEqual(len(a["rq0_naive_vs_correct"]["per_head_delta_naive"]), 24)
        self.assertEqual(b["config"]["sanity_max_abs_dev_vs_step_a"], 0.0)
        self.assertEqual(b["c1_partition_sensitivity"]["n_partitions"], 20)
        self.assertEqual(b["c2_sequence_control"]["baseline"]["n"], self.N_SEQ)
        self.assertLessEqual(c["config"]["sanity_baseline_max_abs_dev_vs_step_a"], n1.C_BASELINE_TOL)
        self.assertIn(c["r1_reading"], ("A", "B", "C"))
        self.assertEqual(sorted(c["r4_source_sensitivity"]["r1_heldout_delta_by_seed"]), [2, 3, 4])
        self.assertLessEqual(d["config"]["sanity_max_abs_dev_vs_step_a"], n1.D_SANITY_TOL)
        self.assertEqual(sorted(d["nospace_rescoring"]), ["mean", "zero"])
        json.dumps(first)  # every result is serialisable

        # Rerun: every sweep now loads from its checkpoint.
        with mock.patch.object(n1, "logprob_of_continuation_batch",
                               wraps=n1.logprob_of_continuation_batch) as lp:
            second = self.run_all(model, self.tmp / "w")
        for x, y in zip(first, second):
            x, y = dict(x), dict(y)
            x.pop("config"), y.pop("config")
            self.assertEqual(json.dumps(x, sort_keys=True), json.dumps(y, sort_keys=True))
        # No per-head forward passes the second time: only baselines and checks.
        self.assertLess(lp.call_count, 60)

    def test_b_stops_when_step_a_file_disagrees(self):
        model = tiny_model(n_layer=2, n_head=12, n_embd=24, seed=1)
        a, _, _, _ = self.run_all(model, self.tmp / "w")
        a["rq2_candidate_vs_controls"]["per_head_delta_heldout"]["0_0"] += 1e-3
        spec = {"hf_id": "tiny-gpt2", "revision": "none", "num_layers": 2, "num_heads": 12,
                "n_sequence": self.N_SEQ, "arith_rescoring": True}
        with mock.patch.dict(n1.MODELS, {"tiny": spec}), mock.patch.object(n1, "N_COPY", 40), \
                mock.patch.object(n1, "N_ARITH", 30):
            ctx = n1.Ctx("tiny", model, TOK, "cpu", self.tmp / "w", self.tmp, None)
            with self.assertRaises(n1.SanityError):
                n1.stage_b(ctx, a)


if __name__ == "__main__":
    unittest.main()
