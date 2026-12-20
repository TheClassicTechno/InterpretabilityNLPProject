"""Exploratory prompt bootstrap following revision/prespec/dec18_sequence_strata.txt."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def intervals(copy, sequence, families):
    rng = np.random.default_rng(20261218)
    def bootstrap(x):
        x = np.asarray(x)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError("Invalid prompt group")
        return rng.choice(x, (10000, len(x))).mean(axis=1)
    def stats(x, samples):
        return [float(x), *np.percentile(samples,[2.5,97.5]).tolist()]
    if len(families) != len(sequence):
        raise ValueError("Missing family")
    baseline = bootstrap(copy)
    numeric = np.asarray(families) == "numerals"
    result = {}
    for key,mask in (("numerals",numeric), ("other",~numeric)):
        x = np.asarray(sequence)[mask]
        draws = bootstrap(x)
        result[key] = dict(n=len(x),drop=stats(x.mean(),draws),
                           contrast=stats(np.mean(copy)-x.mean(),baseline-draws))
    return result


def run(name):
    from scripts.run_qwen_sequence_control import head_effects
    from scripts.run_neurips_experiments import INDUCTION_SEED, per_head_delta_arrays
    from src.ablation import ValidatedHeadAblator
    from src.dataset import get_induction_tasks, get_sequence_continuation_tasks
    from src.model_loader import ModelLoader
    folder = ROOT/"neurips/experiment_results"
    original = json.loads((folder/f"{name}_results.json").read_text())["rq2_candidate_vs_controls"]
    seq = json.loads((folder/f"{name}_camera_ready_robustness.json").read_text())["c2_sequence_control"]
    heads = [tuple(h) for h in original["candidate_heads"]]
    loader = ModelLoader(name,device="cpu")
    loader.load()
    tok = loader.get_tokenizer()
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    abl = ValidatedHeadAblator(loader.get_model(),tok,loader.get_device())
    def effects(q,a,start,ref):
        base,vals = head_effects(abl,q,a,heads,"head_ablation")
        arrays = per_head_delta_arrays(base,vals)
        rows = np.stack([arrays[h][start:] for h in heads])
        np.testing.assert_allclose(rows.mean(axis=1),[ref[f"{i}_{j}"] for i,j in heads],rtol=0,atol=1e-4)
        return rows.mean(axis=0)
    copy = effects(*get_induction_tasks(tok,n=200,seed=INDUCTION_SEED),100,original["per_head_delta_heldout"])
    q,a,fam = get_sequence_continuation_tasks(tok)
    drops = effects(q,a,0,seq["per_head_delta_sequence_control_zero"])
    if len(set(heads))!=5 or len(copy)!=100 or len(fam)!=129 or fam.count("numerals")!=92:
        raise ValueError("Unexpected analysis population")
    return dict(heads=heads,copy=copy.tolist(),sequence=drops.tolist(),families=fam,
                estimates=intervals(copy,drops,fam))


if __name__ == "__main__":
    data = {m: run(m) for m in ("gpt2","distilgpt2")}
    with (ROOT/"revision/experiment_results/sequence_strata.json").open("x") as f:
        json.dump(data,f,indent=2)
