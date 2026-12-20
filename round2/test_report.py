from report import analyze, means
import unittest, json
from pathlib import Path


class Native(unittest.TestCase):
    def test_all_records(self):
        saved = json.loads(Path("result.json").read_text())
        self.assertEqual({n: analyze(n) for n in ["8b", "1.7b"]}, saved)

    def test_same_head(self):
        for n in ["8b", "1.7b"]:
            d = json.loads(Path("native_" + n + ".json").read_text())
            for a, b in zip(d[:10], d[10:20]):
                if a[0]["head"] == b[0]["head"]:
                    self.assertEqual(a, b)

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            means([dict(zero=0, mean=-1, learned=0)])
