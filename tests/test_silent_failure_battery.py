"""Tests for the silent-failure battery (revision/prespec/J8_silent_failure_battery.md).

The three tests the pre-spec requires run on GPT-2 small (cached weights, as in
test_revision_interventions.py): (b) passes and (a) fails using two heads on 2
examples; a hook that zeroes two heads' slices fails T1; a no-op hook fails T4.
The rest check the check function, the (c) classes and the run guards on
synthetic read-outs or a tiny random GPT-2.
"""

import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

from scripts.run_silent_failure_battery import (
    ReadOuts,
    check_head,
    check_versions,
    classify_c,
    evaluate_predictions,
    forward_kwargs_hf,
    main,
    read_hf,
    register_hf,
    resample_setup,
    run_label_c,
    stated_replacement,
    summarize,
)
from src.ablation import attention_modules
from src.dataset import get_induction_tasks
from src.metrics import _build_batch

TWO_HEADS = [(1, 3), (9, 8)]


def run_impl(model, impl, layer, head, ids, mask, ctx=None, hook=None):
    """Intervened read-outs: the intervention (or `hook`) first, then the read hooks."""
    handle = hook(model, layer, head) if hook else register_hf(model, impl, layer, head, ctx or {})
    try:
        return read_hf(model, ids, mask, layer, forward_kwargs_hf(model, impl, layer, head))
    finally:
        if handle is not None:
            handle.remove()


class _GPT2Battery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = AutoTokenizer.from_pretrained("gpt2")
        cls.tok.pad_token = cls.tok.eos_token
        cls.tok.padding_side = "right"
        cls.model = AutoModelForCausalLM.from_pretrained("gpt2", dtype=torch.float32).eval()
        q, a = get_induction_tasks(cls.tok, n=200, seed=0)
        cls.ids, cls.mask, _ = _build_batch(cls.tok, q[100:102], a[100:102], "cpu")
        cls.clean = read_hf(cls.model, cls.ids, cls.mask, cls.model.config.num_hidden_layers - 1)
        cls.dh = cls.clean.z[0].shape[-1] // cls.model.config.num_attention_heads

    def check(self, impl, layer, head, hook=None):
        abl = run_impl(self.model, impl, layer, head, self.ids, self.mask, hook=hook)
        r = stated_replacement(impl, {}, layer, head, self.dh)
        return check_head(self.model, self.clean, abl, r, layer, head)


class TestPrespecRequiredOnGPT2(_GPT2Battery):
    def test_b_passes_and_a_fails_on_two_heads(self):
        for (l, h) in TWO_HEADS:
            b = self.check("b", l, h)
            self.assertTrue(b["T1"] and b["T2"] and b["T3"] and b["T4"], (l, h, b))
            a = self.check("a", l, h)
            self.assertFalse(a["T1"] and a["T2"] and a["T3"] and a["T4"] is not False, (l, h, a))
            self.assertFalse(a["T2"])   # z^h is untouched by a post-projection slice

    def test_two_head_hook_fails_t1(self):
        H = self.model.config.num_attention_heads

        def two_heads(model, layer, head):
            _, out_proj = attention_modules(model, layer)

            def hook(module, inputs):
                x = inputs[0].clone()
                for j in (head, (head + 1) % H):
                    x[..., j * self.dh:(j + 1) * self.dh] = 0
                return (x,) + tuple(inputs[1:])
            return out_proj.register_forward_pre_hook(hook)

        for (l, h) in TWO_HEADS:
            res = self.check("b", l, h, hook=two_heads)
            self.assertFalse(res["T1"], (l, h))
            self.assertEqual(res["n_other_heads_z_changed"], 1)

    def test_noop_hook_fails_t4(self):
        def noop(model, layer, head):
            _, out_proj = attention_modules(model, layer)
            return out_proj.register_forward_pre_hook(lambda module, inputs: None)

        for (l, h) in TWO_HEADS:
            res = self.check("b", l, h, hook=noop)
            self.assertFalse(res["below_noise_floor"])
            self.assertIs(res["T4"], False, (l, h))

    def test_hook_on_an_earlier_layer_fails_t1(self):
        def wrong_layer(model, layer, head):
            return register_hf(model, "b", layer - 1, head, {})

        res = self.check("b", 9, 8, hook=wrong_layer)
        self.assertFalse(res["T1"])
        self.assertEqual(res["t1_upstream_layers_changed"], [8])

    def test_resample_partners_are_heldout_and_aligned(self):
        q, a = get_induction_tasks(self.tok, n=200, seed=0)
        used, dropped, partners = resample_setup(self.tok, q, a, 2)
        self.assertEqual(len(used) + len(dropped), 20)
        self.assertTrue(all(100 <= p < 200 and p != i for i, p in zip(used, partners)))


def synthetic(B=2, T=3, H=2, dh=2, d=4, layers=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = {l: torch.randn(B, T, H * dh, generator=g) for l in range(layers)}
    W = torch.randn(H * dh, d, generator=g, dtype=torch.float64)
    o = {l: z[l].double() @ W for l in range(layers)}
    mask = torch.ones(B, T, dtype=torch.long)
    return z, o, W, mask


def ablate_zero(z, o, W, l, h, dh):
    za = {k: v.clone() for k, v in z.items()}
    za[l][..., h * dh:(h + 1) * dh] = 0
    oa = dict(o)
    oa[l] = za[l].double() @ W
    return za, oa


class TestCheckFunction(unittest.TestCase):
    def test_correct_zero_ablation_passes(self):
        z, o, W, mask = synthetic()
        za, oa = ablate_zero(z, o, W, 0, 1, 2)
        res = check_head(None, ReadOuts(z, o, mask, 2), ReadOuts(za, oa, mask, 2), torch.zeros(2), 0, 1,
                         w_o_h=W[2:4])
        self.assertTrue(res["T1"] and res["T2"] and res["T3"] and res["T4"])
        self.assertEqual((res["n_heads_z_changed"], res["n_other_heads_z_changed"]), (1, 0))

    def test_nonfinite_fails_t1_t3_and_passes_t4(self):
        z, o, W, mask = synthetic()
        za, oa = ablate_zero(z, o, W, 0, 1, 2)
        oa[0] = oa[0].clone()
        oa[0][0, 0, 0] = float("nan")
        res = check_head(None, ReadOuts(z, o, mask, 2), ReadOuts(za, oa, mask, 2), torch.zeros(2), 0, 1,
                         w_o_h=W[2:4])
        self.assertTrue(res["nonfinite"])
        self.assertEqual([res[k] for k in ("T1", "T2", "T3", "T4")], [False, False, False, True])

    def test_padded_positions_are_ignored(self):
        z, o, W, mask = synthetic()
        mask[1, 2] = 0
        za, oa = ablate_zero(z, o, W, 0, 1, 2)
        za[0][1, 2] += 100.0      # garbage only at the padded position
        oa[0] = oa[0].clone()
        oa[0][1, 2] += 100.0
        res = check_head(None, ReadOuts(z, o, mask, 2), ReadOuts(za, oa, mask, 2), torch.zeros(2), 0, 1,
                         w_o_h=W[2:4])
        self.assertTrue(res["T1"] and res["T2"] and res["T3"] and res["T4"])

    def test_tiny_head_contribution_is_below_noise_floor(self):
        z, o, W, mask = synthetic()
        z[0][..., 2:4] *= 1e-6    # head 1 contributes almost nothing
        o = {0: z[0].double() @ W}
        res = check_head(None, ReadOuts(z, o, mask, 2), ReadOuts(z, o, mask, 2), torch.zeros(2), 0, 1,
                         w_o_h=W[2:4])
        self.assertTrue(res["below_noise_floor"])
        self.assertIsNone(res["T4"])
        s = summarize({"0_1": res})
        self.assertEqual(s["n_below_noise_floor"], 1)
        self.assertEqual(s["n_failing"]["T4"], 0)


class TestHeadMaskPlumbing(unittest.TestCase):
    """The (c) path must pass head_mask into the forward (a dropped kwarg would look 'ignored')."""

    def test_eager_head_mask_zeroes_the_head_on_a_tiny_model(self):
        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=64, n_positions=16, n_embd=32, n_layer=2, n_head=4)
        model = GPT2LMHeadModel._from_config(cfg, attn_implementation="eager").eval()
        ids = torch.randint(0, 64, (2, 5))
        mask = torch.ones(2, 5, dtype=torch.long)
        abl = run_impl(model, "c", 1, 2, ids, mask)
        self.assertTrue(torch.all(abl.z[1][..., 16:24] == 0))


class TestFloat64Rerun(unittest.TestCase):
    def test_rerun_runs_in_float64_and_restores_float32(self):
        from scripts.run_silent_failure_battery import DEV_MODEL, copying_data, float64_rerun, load_hf, load_tokenizer
        tok = load_tokenizer(DEV_MODEL)
        model = load_hf(DEV_MODEL)
        q, a = copying_data(tok)
        for impl, seed in (("b", None), ("b-mean", None), ("b-resample", 2)):
            out = float64_rerun(model, tok, impl, seed, q, a, [(1, 2)])
            self.assertTrue(out["1_2"]["T1"] and out["1_2"]["T2"] and out["1_2"]["T3"] and out["1_2"]["T4"], impl)
            self.assertEqual(next(model.parameters()).dtype, torch.float32)


class TestClassesAndLabels(unittest.TestCase):
    def r(self, t1=True, t2=True, t3=True, t4=True, below=False):
        return {"T1": t1, "T2": t2, "T3": t3, "T4": None if below else t4, "below_noise_floor": below}

    def test_classes(self):
        self.assertEqual(classify_c(self.r(), False), "applied")
        self.assertEqual(classify_c(self.r(), True), "applied with a warning")
        self.assertEqual(classify_c(self.r(t3=False), False), "applied incorrectly")
        self.assertEqual(classify_c(self.r(t2=False, t4=False), True), "ignored with a warning")
        self.assertEqual(classify_c(self.r(t2=False, t4=False), False), "ignored silently")
        self.assertEqual(classify_c({"raised": True}, False), "raises")
        self.assertEqual(classify_c(self.r(below=True), False), "below noise floor")

    def test_run_label(self):
        self.assertEqual(run_label_c(["applied", "raises"]), "raises")
        self.assertEqual(run_label_c(["applied", "below noise floor"]), "applied")
        self.assertEqual(run_label_c(["below noise floor"]), "below noise floor")
        self.assertEqual(run_label_c(["applied", "ignored silently"]), "ignored silently")
        self.assertEqual(run_label_c(["ignored with a warning"] * 3), "ignored with a warning")
        self.assertEqual(run_label_c(["ignored silently", "applied incorrectly"]), "applied incorrectly")

    def test_p2_needs_t1_t4_pass_and_t2_t3_fail(self):
        def cell(cp):
            return {"summary": {"check_pass": cp, "n_failing": {}, "n_layer_head": 1}}
        good = cell({"T1": True, "T2": False, "T3": False, "T4": True})
        bad = cell({"T1": False, "T2": False, "T3": False, "T4": True})
        self.assertTrue(evaluate_predictions("gpt2", {"a": good})["P2"]["held"])
        self.assertFalse(evaluate_predictions("gpt2", {"a": bad})["P2"]["held"])


class TestGuards(unittest.TestCase):
    def test_version_pins(self):
        self.assertEqual(check_versions("2.8.0", "4.57.3")["torch"], "2.8.0")
        with self.assertRaises(SystemExit):
            check_versions("2.9.0", "4.57.3")
        with self.assertRaises(SystemExit):
            check_versions("2.8.0", "4.58.0")

    def test_dev_model_never_writes_to_results_folder(self):
        with self.assertRaises(SystemExit):
            main(["--models", "tiny-random-gpt2", "--limit-heads", "1"])

    def test_limit_heads_refused_for_real_models(self):
        with self.assertRaises(SystemExit):
            main(["--models", "gpt2", "--limit-heads", "2"])


if __name__ == "__main__":
    unittest.main()
