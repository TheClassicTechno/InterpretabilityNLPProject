import math
import unittest, refit, numpy as np, report as p


class Tests(unittest.TestCase):
    def test_disjoint(self):
        ids = refit.draw_indices()
        order = np.random.default_rng(20261218).permutation(70)
        self.assertEqual(ids.shape, (10, 20))
        self.assertFalse(set(order[ids].flat) & set(order[20:]))
        for model in ("8b", "1.7b"):
            r = p.read("refit_" + model + ".json")
            self.assertLessEqual(r["drift"], 0.5)
            self.assertEqual(len(r["runs"]), 10)
            for row, i in zip(r["runs"], ids):
                self.assertEqual(row["unique"], len(set(i)))
                self.assertLessEqual(row["best"], row["start"])
                self.assertTrue(all(math.isfinite(x) for x in row.values()))

    def test_controls(self):
        for m, h in [("1.7b", 14), ("8b", 25)]:
            fixed = p.read("fixed_" + m + ".json")["runs"]
            free = p.read("refit_" + m + ".json")["runs"]
            self.assertEqual(len(fixed), 10)
            for a, b in zip(fixed, free):
                self.assertEqual(a["unique"], b["unique"])
                self.assertEqual(a["head"], h)
                if b["head"] == h:
                    self.assertEqual(a, b)

    def test_summary(self):
        for k in ("fixed", "refit", "split"):
            self.assertEqual(
                p.read("results.json")[k],
                p.json.loads(p.json.dumps(p.interpret(k + "_"))),
            )

    def test_splits(self):
        splits = list(refit.partitions(True))
        self.assertEqual(len(splits), 10)
        for train, test in splits:
            self.assertEqual((len(train), len(test)), (20, 50))
            self.assertEqual(set(train) | set(test), set(range(70)))
        for m in ("1.7b", "8b"):
            rows = p.read("split_" + m + ".json")["runs"]
            self.assertEqual(len(rows), 10)
            self.assertTrue(
                all(r["unique"] == 20 and r["best"] <= r["start"] for r in rows)
            )
