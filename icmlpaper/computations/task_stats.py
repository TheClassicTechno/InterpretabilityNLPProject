"""Examples and statistics for the task-generation appendix (no model forward passes).
Uses the repo's own generators with the seeds recorded in the result configs."""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from src.dataset import (get_induction_tasks, get_arithmetic_control_tasks, get_sequence_continuation_tasks,
                         get_ioi_tasks, _build_word_pool, IOI_TEMPLATES_BABA, _IOI_NAMES, _IOI_PLACES,
                         _IOI_OBJECTS, _single_token_words)
from src.revision_tasks import get_variable_length_copying_tasks

tok = AutoTokenizer.from_pretrained("gpt2")
L = lambda q, a: len(tok.encode(q + a))
out = {"tokenizer": "gpt2"}
q, a = get_induction_tasks(tok, n=200, seed=0)
out["copying"] = {"n": len(q), "seed": 0, "word_pool": len(_build_word_pool(tok)), "example": [q[0], a[0]],
                  "token_length_counts": dict(collections.Counter(L(x, y) for x, y in zip(q, a)))}
q, a = get_arithmetic_control_tasks(tok, n=200, seed=1, max_operand=20)
out["arithmetic"] = {"n": len(q), "seed": 1, "max_operand": 20, "example": [q[0], a[0]],
                     "distinct_pairs": len(set(q))}
q, a, fam = get_sequence_continuation_tasks(tok)
out["sequence_control"] = {"n": len(q), "family_counts": dict(collections.Counter(fam)),
                           "example_per_family": {f: [q[fam.index(f)], a[fam.index(f)]] for f in sorted(set(fam))},
                           "answer_in_prompt": sum(y.strip() in x.split() for x, y in zip(q, a))}
q, a, lens = get_variable_length_copying_tasks(tok, n_per_length=50, seed_base=100)
out["variable_length_copying"] = {"n": len(q), "per_length": dict(collections.Counter(lens)),
                                  "example_per_length": {str(k): [q[lens.index(k)], a[lens.index(k)]] for k in sorted(set(lens))}}
ioi = get_ioi_tasks(tok, n=200, seed=0)
out["ioi"] = {"n": len(ioi), "seed": 0, "n_templates": len(IOI_TEMPLATES_BABA),
              "templates_used": len({e["template"] for e in ioi}),
              "order_counts": dict(collections.Counter(e["order"] for e in ioi)),
              "single_token_names": len(_single_token_words(tok, _IOI_NAMES)),
              "single_token_places": len(_single_token_words(tok, _IOI_PLACES)),
              "single_token_objects": len(_single_token_words(tok, _IOI_OBJECTS)),
              "example": {k: ioi[0][k] for k in ("prompt", "io", "s", "abc_prompt", "order")}}
dst = Path(__file__).with_name("task_stats.json")
dst.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
