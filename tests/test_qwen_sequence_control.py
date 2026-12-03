"""Tests for the Qwen2.5 format-matched sequence-continuation control (Task 1).

"x1 x2 x3 x4 . x5 x6 x7" -> " x8" over familiar orderings, built for the
Qwen2.5 tokenizer (which splits " 8" into " " + "8").
"""
import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"

# Per-ordering yield under the pinned Qwen tokenizer (92 in total).
EXPECTED_FAMILY_COUNTS = {
    "letters_upper": 19, "letters_lower": 19, "number_words": 13,
    "number_words_capitalized": 5, "months": 12, "month_abbreviations": 12,
    "days": 0, "roman_numerals": 9, "ordinals": 3,
}

# SHA-256 of the existing generators' outputs (one tab-joined line per
# example; IOI as sorted-key JSON), recorded on main (1f3667e) before the
# Qwen generator was added.
EXISTING_SHA256 = {
    ("gpt2", "induction_n200_seed0"): "e3785aa47176d9940d66eff19bcf78febcb37e3ef18cec093235fa70fa69756f",
    ("gpt2", "arithmetic_n200_seed1"): "2c291be2af7e4670f5aaaceb77932338242c558a0797f8035fc948ffd5315cc0",
    ("gpt2", "sequence"): "559464721b29c8a1ef02bc438c62077110aa79f3be67fc83c2fb06cce634e47b",
    ("gpt2", "ioi_n50_seed0"): "43eeac6a799cd97125f2237207137738cd0f005b5bc6d97f2698ca90e8c61c27",
    ("qwen", "induction_n200_seed0"): "e3785aa47176d9940d66eff19bcf78febcb37e3ef18cec093235fa70fa69756f",
    ("qwen", "arithmetic_n200_seed1"): "2c291be2af7e4670f5aaaceb77932338242c558a0797f8035fc948ffd5315cc0",
    ("qwen", "sequence"): "0c272672756d25a0aa14b00ac07ad13c6a5f64cba4e47ecad08271bd0027f55a",
    ("qwen", "ioi_n50_seed0"): "cf5306be4fbb58a6da1add5962adab36210ceb5f4d099f497aab3100627b1d98",
}


def rows_sha256(*cols):
    return hashlib.sha256("\n".join("\t".join(map(str, r)) for r in zip(*cols)).encode("utf-8")).hexdigest()


def load_tokenizers():
    from transformers import AutoTokenizer
    from src.model_loader import PINNED_REVISIONS
    qwen = AutoTokenizer.from_pretrained(QWEN, revision=PINNED_REVISIONS[QWEN])
    return {"gpt2": AutoTokenizer.from_pretrained("gpt2"), "qwen": qwen}


class TestQwenSequenceContinuationTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.dataset import get_qwen_sequence_continuation_tasks
        cls.tok = load_tokenizers()["qwen"]
        cls.generate = staticmethod(get_qwen_sequence_continuation_tasks)
        cls.qs, cls.ans, cls.families = get_qwen_sequence_continuation_tasks(cls.tok, seed=0)

    def test_every_answer_is_one_space_prefixed_token(self):
        for a in self.ans:
            self.assertTrue(a.startswith(" ") and not a.startswith("  "))
            self.assertEqual(len(self.tok.encode(a)), 1, a)

    def test_answer_never_appears_in_the_prompt(self):
        for q, a in zip(self.qs, self.ans):
            self.assertNotIn(a.strip(), q.replace(" . ", " ").split(" "), q)

    def test_examples_are_prefix_stable(self):
        from src.metrics import is_valid_qa, tokenize_qa
        for q, a in zip(self.qs, self.ans):
            self.assertTrue(is_valid_qa(self.tok, q, a), q)
            prefix_ids, full_ids = tokenize_qa(self.tok, q, a)
            self.assertEqual(len(full_ids), len(prefix_ids) + 1)

    def test_format_matches_the_copying_template(self):
        for q in self.qs:
            left, right = q.split(" . ")
            self.assertEqual(len(left.split(" ")), 4)
            self.assertEqual(len(right.split(" ")), 3)

    def test_consecutive_items_of_one_ordering(self):
        from src.dataset import _QWEN_ORDERED_SEQUENCES
        pool = {fam: (items, cyc) for fam, items, cyc in _QWEN_ORDERED_SEQUENCES}
        for q, a, fam in zip(self.qs, self.ans, self.families):
            items, cyclic = pool[fam]
            window = q.replace(" . ", " ").split(" ") + [a.strip()]
            start = items.index(window[0])
            span = items + items if cyclic else items
            self.assertEqual(span[start:start + 8], window, q)
        self.assertIn(("I II III IV . V VI VII", " VIII"), list(zip(self.qs, self.ans)))
        # a wrapped month window
        self.assertIn(("September October November December . January February March", " April"),
                      list(zip(self.qs, self.ans)))

    def test_per_ordering_counts(self):
        counts = Counter(self.families)
        for fam, expected in EXPECTED_FAMILY_COUNTS.items():
            self.assertEqual(counts.get(fam, 0), expected, fam)
        self.assertEqual(len(self.qs), 92)
        self.assertEqual(len(set(self.qs)), len(self.qs))

    def test_same_seed_gives_the_same_examples(self):
        again = self.generate(self.tok, seed=0)
        self.assertEqual(again, (self.qs, self.ans, self.families))
        other = self.generate(self.tok, seed=1)
        self.assertNotEqual(other[0], self.qs)  # the seed changes the order ...
        self.assertEqual(sorted(zip(*other)), sorted(zip(self.qs, self.ans, self.families)))  # ... not the set

    def test_n_takes_a_prefix_and_refuses_more_than_exist(self):
        qs, ans, fams = self.generate(self.tok, n=10, seed=0)
        self.assertEqual((qs, ans, fams), (self.qs[:10], self.ans[:10], self.families[:10]))
        with self.assertRaises(RuntimeError):
            self.generate(self.tok, n=93, seed=0)


class TestExistingGeneratorsUnchanged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toks = load_tokenizers()

    def test_outputs_match_main(self):
        from src.dataset import (
            get_arithmetic_control_tasks,
            get_induction_tasks,
            get_ioi_tasks,
            get_sequence_continuation_tasks,
        )
        for name, tok in self.toks.items():
            got = {
                "induction_n200_seed0": rows_sha256(*get_induction_tasks(tok, n=200, seed=0)),
                "arithmetic_n200_seed1": rows_sha256(
                    *get_arithmetic_control_tasks(tok, n=200, seed=1, max_operand=20)),
                "sequence": rows_sha256(*get_sequence_continuation_tasks(tok)),
                "ioi_n50_seed0": hashlib.sha256(
                    json.dumps(get_ioi_tasks(tok, n=50, seed=0), sort_keys=True).encode()).hexdigest(),
            }
            for key, digest in got.items():
                self.assertEqual(digest, EXISTING_SHA256[(name, key)], (name, key))

    def test_gpt2_sequence_control_keeps_only_37_examples_for_qwen(self):
        from src.dataset import get_sequence_continuation_tasks
        self.assertEqual(len(get_sequence_continuation_tasks(self.toks["gpt2"])[0]), 129)
        self.assertEqual(len(get_sequence_continuation_tasks(self.toks["qwen"])[0]), 37)


if __name__ == "__main__":
    unittest.main()
