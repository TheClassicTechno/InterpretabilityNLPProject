import json
from pathlib import Path
import unittest
from battery_check import validate


class CheckInputs(unittest.TestCase):
    def test_all_models(self):
        for name in ("gpt2","distilgpt2","qwen2.5-1.5b-instruct"):
            data = json.loads((Path(__file__).resolve().parents[1] /
                        f"revision/experiment_results/silent_failure_battery_{name}.json").read_text())
            validate(name,data)
            data["implementations"]["b"]["per_layer_head"].popitem()
            with self.assertRaises(ValueError):
                validate(name,data)
