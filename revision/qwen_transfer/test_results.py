import unittest, json
from pathlib import Path


class Transfer(unittest.TestCase):
    def test_kl(self):
        for model in ["8b", "1.7b"]:
            path = Path(__file__).parent / model
            d = json.loads((path / "replay.json").read_text())
            self.assertLessEqual(d["discovery_fitted_kl"], d["discovery_mean_kl"])
            r = json.loads((path / "native.json").read_text())
            self.assertEqual(r["intact"]["drop"], 0)
            for k in d["eval"]:
                self.assertGreaterEqual(r[k]["kl"], 0)
                self.assertIn(r[k]["correct"], range(51))
            self.assertAlmostEqual(
                r["joint"]["drop"] - r["zero"]["drop"] - r["other"]["drop"],
                r["interaction"][0],
                places=6,
            )

    def test_source(self):
        for model in ["8b", "1.7b"]:
            path = Path(__file__).parent / model
            d = json.loads((path / "mediation.json").read_text())
            self.assertEqual(
                d["source_head"],
                json.loads((path / "replay.json").read_text())["heads"][0],
            )
            for k in ("candidate_change", "lesion_drop", "downstream_change"):
                self.assertLessEqual(d[k]["ci"][0], d[k]["mean"])
                self.assertGreaterEqual(d[k]["ci"][1], d[k]["mean"])
