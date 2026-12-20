"""Hand-computed checks of the J6 ranking metrics (written before the J6 run)."""

import unittest

from scripts.run_ioi_circuit_recovery import SETS, auc, precision_at, stratified_auc


class CircuitRecoveryMetricTests(unittest.TestCase):
    def test_auc_perfect_and_reversed(self):
        sc = {(0, 0): 3.0, (0, 1): 2.0, (1, 0): 1.0, (1, 1): 0.0}
        self.assertEqual(auc(sc, {(0, 0), (0, 1)}), 1.0)
        self.assertEqual(auc(sc, {(1, 0), (1, 1)}), 0.0)

    def test_auc_ties_count_half(self):
        sc = {(0, 0): 1.0, (0, 1): 1.0, (0, 2): 0.0}
        # (0,0) ties (0,1) -> 0.5 and beats (0,2) -> 1, so 0.75
        self.assertAlmostEqual(auc(sc, {(0, 0)}), 0.75)

    def test_stratified_ignores_layer_shortcut(self):
        # The positive sits in the higher-scoring layer but loses within it.
        sc = {(0, 0): 0.0, (0, 1): 0.1, (1, 0): 5.0, (1, 1): 6.0}
        P = {(1, 0)}
        self.assertAlmostEqual(auc(sc, P), 2 / 3)
        self.assertEqual(stratified_auc(sc, P), 0.0)

    def test_stratified_equal_pair_weight(self):
        sc = {(0, 0): 2.0, (0, 1): 1.0, (0, 2): 3.0, (1, 0): 1.0, (1, 1): 0.0}
        # layer 0: one win, one loss; layer 1: one win -> 2/3
        self.assertAlmostEqual(stratified_auc(sc, {(0, 0), (1, 0)}), 2 / 3)

    def test_precision_at_k(self):
        sc = {(0, 0): 3.0, (0, 1): 2.0, (1, 0): 1.0, (1, 1): 0.0}
        self.assertEqual(precision_at(sc, {(0, 0), (1, 0)}, 2), 0.5)

    def test_circuit_set_sizes(self):
        self.assertEqual(len(SETS["primary_26"]), 26)
        self.assertEqual(len(SETS["sensA_23"]), 23)
        self.assertEqual(len(SETS["sensB_core9"]), 9)


if __name__ == "__main__":
    unittest.main()
