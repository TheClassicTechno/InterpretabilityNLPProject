import unittest

import audit as a
import numpy as np


class Audit(unittest.TestCase):
    def test_ties(self):
        np.testing.assert_allclose(a.stability(np.ones((20, 2))), [0.5, 0.5])

    def test_separation(self):
        np.testing.assert_array_equal(a.stability(np.tile([1.0, 2.0], (20, 1))), [0, 1])

    def test_pair(self):
        self.assertEqual(a.paired(np.zeros(50)), [0, 0, 0])
        with self.assertRaises(ValueError):
            a.paired(np.ones(49))

    def test_splits(self):
        r = a.split_stability("gpt2")
        self.assertEqual((r["common_heads"], r["identical_pairs"]), (4, 171))

    def test_saved_replay(self):
        r = a.json.loads(a.Path(__file__).with_name("results.json").read_text())
        for m in ("1.7b", "8b"):
            v = r[m]
            self.assertEqual(v["cpu_head"], v["original_head"])
            self.assertLessEqual(v["max_logit_delta"], 0.5)
            self.assertAlmostEqual(sum(v["selection_frequencies"]), 1)
            self.assertAlmostEqual(
                v["learned_minus_mean"][0],
                v["cpu_kl"]["learned"][0] - v["cpu_kl"]["mean"][0],
            )
