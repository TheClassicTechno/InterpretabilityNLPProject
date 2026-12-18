"""Window rules of the v2 sequence control (J4), with a stub tokenizer."""

import unittest

from src.sequence_v2 import ACYCLIC, CYCLIC, WINDOW, sequence_windows


class StubTokenizer:
    """Every ' word' is one token except words in `multi` (two tokens)."""

    def __init__(self, multi=()):
        self.multi = set(multi)

    def encode(self, text):
        return [0, 0] if text.strip() in self.multi else [0]


class SequenceV2Tests(unittest.TestCase):
    def test_all_single_token_counts(self):
        w = sequence_windows(StubTokenizer())
        expected = sum(len(v) - WINDOW + 1 for v in ACYCLIC.values()) + sum(len(v) for v in CYCLIC.values())
        self.assertEqual(len(w), expected)

    def test_cyclic_windows_wrap(self):
        w = [x for f, x in sequence_windows(StubTokenizer()) if f == "days"]
        self.assertEqual(len(w), 7)
        self.assertIn(["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                       "Saturday", "Sunday"], w)

    def test_numerals_dropped_when_digits_split(self):
        tok = StubTokenizer(multi=[str(i) for i in range(1, 100)])
        fams = {f for f, _ in sequence_windows(tok)}
        self.assertNotIn("numerals", fams)

    def test_longest_run_for_acyclic_gap(self):
        tok = StubTokenizer(multi=["eleventh"])
        w = [x for f, x in sequence_windows(tok) if f == "ordinals"]
        # runs: first..tenth (10) and twelfth..twentieth (9): keep the 10-run -> 3 windows
        self.assertEqual(len(w), 3)
        self.assertEqual(w[0][0], "first")

    def test_cyclic_family_with_gap_is_dropped(self):
        tok = StubTokenizer(multi=["Wed"])
        self.assertNotIn("day_abbr", {f for f, _ in sequence_windows(tok)})


if __name__ == "__main__":
    unittest.main()
