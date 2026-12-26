import unittest
import numpy as np
import json
from .report import root, runs, stats


class Design(unittest.TestCase):
    def test_sample(self):
        for task in ("ioi", "gt"):
            data = json.loads((root / f"{task}.json").read_text())
            groups = set()
            for key, n in dict(
                pilot=100, discovery=200, fit=200, tune=100, test=600
            ).items():
                self.assertEqual(len(data[key]), n)
                for e in data[key]:
                    self.assertNotIn(tuple(e["group"]), groups)
                    groups.add(tuple(e["group"]))
                    for k in ["altids", "neutralids", "kids"]:
                        self.assertEqual(len(e[k]), len(e["cids"]))
                        self.assertEqual(
                            sum(x != y for x, y in zip(e[k], e["cids"])), 1
                        )
                    if task == "gt":
                        self.assertGreaterEqual(abs(e["target"] - e["foil"]), 20)
                        self.assertEqual(e["cids"][-1], e["cids"][-6])
                if task == "ioi":
                    self.assertEqual(
                        sum(e["order"] == "ABBA" for e in data[key]), n // 2
                    )

    def test_bootstrap(self):
        self.assertEqual(stats([1, 2, 3], np.array([2, 4, 6])), [0.5, 0.5, 0.5])

    def test_selections(self):
        for path in runs.glob("*_selection.json"):
            s = json.loads(path.read_text())
            self.assertEqual(len(s["recovery"]), 144)
            self.assertTrue(all(len(v) == 200 for v in s["recovery"].values()))
            ranking = sorted(s["recovery"], key=lambda k: -np.mean(s["recovery"][k]))
            self.assertEqual([f"{l}.{h}" for l, h in s["top"]], ranking[:5])
            self.assertEqual(len(s["sets"]), 20)
            self.assertTrue(all(l > s["a"][0] for l, h in s["b"]))
            for group, src in [(s["controls"], s["top"])] + [
                (g, s["b"]) for g in s["sets"]
            ]:
                self.assertEqual([l for l, h in group], [l for l, h in src])
                self.assertFalse(any(x in src for x in group))
                self.assertEqual(len(set(map(tuple, group))), len(group))

    def test_results(self):
        for path in runs.glob("*_test.json"):
            raw = json.loads(path.read_text())
            self.assertTrue(all(len(v) == 600 for v in raw.values()))
            np.testing.assert_allclose(raw["clean"], raw["check"], atol=1e-8)
            self.assertFalse(any(i == j for i, j in enumerate(raw["donor"])))
            if "suffix" in raw:
                p = np.asarray(raw["suffix"])
                y = np.array(
                    [
                        e["target"]
                        for e in json.loads((root / "gt.json").read_text())["test"]
                    ]
                )
                computed = [v[i + 1 :].sum() - v[: i + 1].sum() for i, v in zip(y, p)]
                np.testing.assert_allclose(raw["clean"], computed, atol=1e-10)
                self.assertTrue(np.all(p.sum(1) <= 1))

    def test_alternatives(self):
        for path in runs.glob("*_alt_*.json"):
            saved = json.loads(path.read_text())
            d = saved["rows"]
            self.assertAlmostEqual(np.linalg.norm(saved["meta"]["direction"]), 1)
            self.assertEqual(sum(key.startswith("random") for key in d), 50)
            self.assertTrue(all(len(v) == 600 for v in d.values()))
            for k, v in d.items():
                if k.endswith("_kl"):
                    self.assertGreaterEqual(min(v), -1e-10)
            scores = json.loads(
                (runs / (path.name.split("_")[0] + "_test.json")).read_text()
            )
            site = "restore_" + ".".join(map(str, saved["meta"]["site"]))
            if site in scores:
                np.testing.assert_allclose(
                    d["k_full"], np.subtract(scores[site], scores["corrupt"]), atol=1e-8
                )

    def test_extra_groups(self):
        for task in ["ioi", "gt"]:
            data = json.loads((runs / f"{task}_generalization.json").read_text())
            self.assertEqual(len({tuple(x["group"]) for x in data["items"]}), 100)
            self.assertEqual(len({tuple(x["cids"]) for x in data["items"]}), 100)
            self.assertTrue(all(len(x) == 100 for x in data["scores"].values()))

    def test_large_model_pairing(self):
        files = [
            json.loads((runs / f"qwen_{size}.json").read_text())
            for size in ["1.7b", "8b"]
        ]
        for run in files:
            self.assertEqual(len(run["pilot"]), 32)
            self.assertEqual(len(run["drops"]), 40)
            self.assertEqual(len(run["test"]), 100)
            self.assertGreater(run["b"][0], run["a"][0])
            self.assertEqual(run["b"][0], run["control"][0])
            self.assertEqual(
                run["a"], run["sites"][np.argmax(np.mean(run["drops"], axis=0))]
            )
            self.assertEqual(
                run["b"],
                run["candidates"][np.argmax(np.mean(run["responses"], axis=0))],
            )
        self.assertEqual(
            [r["i"] for r in files[0]["test"]], [r["i"] for r in files[1]["test"]]
        )
