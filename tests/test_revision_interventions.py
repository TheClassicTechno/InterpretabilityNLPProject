import unittest

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ablation import attention_modules
from src.dataset import get_induction_tasks
from src.metrics import logprob_of_continuation_batch
from src.position_mean import compute_position_means, length_groups, register_position_mean
from src.revision_tasks import get_variable_length_copying_tasks, stratified_split


class _GPT2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tok = AutoTokenizer.from_pretrained("gpt2")
        cls.tok.pad_token = cls.tok.eos_token
        cls.model = AutoModelForCausalLM.from_pretrained("gpt2").eval()


class TestVariableLengthCopying(_GPT2):
    def test_format_offsets_and_split(self):
        q, a, lens = get_variable_length_copying_tasks(self.tok, n_per_length=10)
        self.assertEqual(len(q), 40)
        for question, answer, L in zip(q, a, lens):
            words = question.split(" ")
            self.assertEqual(len(words), 2 * L)            # L words, ".", L-1 words
            self.assertEqual(words[L], ".")
            self.assertEqual(words[:L - 1], words[L + 1:])  # repeated prefix
            self.assertEqual(answer, " " + words[L - 1])
            self.assertEqual(len(set(words[:L])), L)        # distinct words
            ids = self.tok(question)["input_ids"]
            # one token per item, except the first word may split (no leading space)
            first_extra = len(self.tok(words[0])["input_ids"]) - 1
            self.assertEqual(len(ids), 2 * L + first_extra)
            # offset from the prediction position back to the answer token is L
            ans_id = self.tok(answer)["input_ids"][0]
            self.assertEqual(ids[len(ids) - 1 - L], ans_id)
        disc, held = stratified_split(lens, 5)
        self.assertEqual(len(disc), 20)
        self.assertEqual(sorted(disc + held), list(range(40)))
        for L in (3, 4, 5, 6):
            self.assertEqual(sum(lens[i] == L for i in disc), 5)

    def test_deterministic(self):
        self.assertEqual(get_variable_length_copying_tasks(self.tok, 5),
                         get_variable_length_copying_tasks(self.tok, 5))


class TestPositionMean(_GPT2):
    def test_single_example_reference_is_identity(self):
        q, a = get_induction_tasks(self.tok, n=4, seed=0)
        base = logprob_of_continuation_batch(self.model, self.tok, q[:1], a[:1])
        means = compute_position_means(self.model, self.tok, q[:1], a[:1])
        h = register_position_mean(self.model, 0, 0, means)
        try:
            abl = logprob_of_continuation_batch(self.model, self.tok, q[:1], a[:1])
        finally:
            h.remove()
        self.assertAlmostEqual(base[0], abl[0], places=5)

    def test_changes_only_one_head_slice(self):
        q, a = get_induction_tasks(self.tok, n=40, seed=0)
        groups = length_groups(self.tok, q, a)
        idx = groups[9][:6]
        q, a = [q[i] for i in idx], [a[i] for i in idx]
        means = compute_position_means(self.model, self.tok, q[:3], a[:3])
        _, out_proj = attention_modules(self.model, 2)
        seen = {}
        cap = out_proj.register_forward_pre_hook(lambda m, i: seen.__setitem__("x", i[0].clone()))
        from src.metrics import _build_batch
        ids, mask, _ = _build_batch(self.tok, q[3:], a[3:], "cpu")
        self.model(input_ids=ids, attention_mask=mask)
        clean = seen["x"]
        cap.remove()
        h = register_position_mean(self.model, 2, 5, means)   # registered first, runs first
        cap = out_proj.register_forward_pre_hook(lambda m, i: seen.__setitem__("x", i[0].clone()))
        try:
            self.model(input_ids=ids, attention_mask=mask)
        finally:
            h.remove()
            cap.remove()
        patched = seen["x"]
        d = 64
        outside = torch.cat([clean[..., :5 * d] - patched[..., :5 * d],
                             clean[..., 6 * d:] - patched[..., 6 * d:]], dim=-1)
        self.assertEqual(float(outside.abs().max()), 0.0)
        expected = means[2][:, 5 * d:6 * d].unsqueeze(0).expand_as(patched[..., 5 * d:6 * d])
        self.assertTrue(torch.allclose(patched[..., 5 * d:6 * d], expected))

    def test_rejects_padding(self):
        q = ["dog cat", "dog cat sun moon"]
        with self.assertRaises(ValueError):
            compute_position_means(self.model, self.tok, q, [" x", " y"])


if __name__ == "__main__":
    unittest.main()
