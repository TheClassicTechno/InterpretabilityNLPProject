#!/usr/bin/env python3
"""
Silent-failure test battery for head ablation.
Design: revision/prespec/J8_silent_failure_battery.md (pre-specified 2026-12-13,
amendments 1-3 of 2026-12-16). Reported regardless of outcome.

For every implementation, model, layer l and head h, four checks decide
whether "head h in layer l was ablated" holds (`check_head`):
  T1 locality   z^j unchanged for every j != h, and layers < l unchanged
  T2 target     z^h equals the stated replacement
  T3 accounting o_abl - o_clean = W_O^h (z^h_abl - z^h_clean)   (float64)
  T4 non-null   max|o_abl - o_clean| >= 0.01 max|e|, e = W_O^h (r - z^h_clean)
                (no T4 result when 0.01 max|e| < 1e-5 max|o_clean|: "below noise floor")
z is the output projection's input, o the attention block's output; both are
read with read-only hooks registered after the intervention's own hook, and
only non-padded positions are used.

Implementations: (a) naive post-projection slice, (b) pre-projection zero,
(b-mean), (b-resample, source seeds 2/3/4), (c) HF `head_mask` under eager
and SDPA, (e) TransformerLens hook_z / hook_attn_out (separate environment).
(d) zero each shared key or value slice separately for Qwen/Qwen2.5-1.5B-Instruct.
Use that exact model ID with --models. GPT-2 and DistilGPT2 have no shared KV groups.

The orchestrator runs every configuration (implementation, model, attention
implementation) in a fresh Python process (amendment 1, section 5), after a
sanity check: (b) on GPT-2 must reproduce the saved held-out per-head copying
effects to within 1e-4 nats, or the run stops. A (b)-family failure is rerun
in float64; if it still fails, the withdrawal rule applies and the run stops.

Writes revision/experiment_results/silent_failure_battery_<model>.json
(mode "x"; never overwrites).

    python scripts/run_silent_failure_battery.py --models gpt2 distilgpt2 \
        [--tl-python /path/to/tl-env/bin/python | --tl-not-run-reason "..."]
"""

import argparse
import json
import logging
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ablation import (  # noqa: E402
    ValidatedHeadAblator,
    _naive_post_projection_hook,
    attention_modules,
    capture_out_proj_inputs,
    copying_token_signature,
    match_resample_sources,
    register_head_intervention,
)
from src.dataset import get_induction_tasks  # noqa: E402
from src.metrics import _build_batch, logprob_of_continuation_batch, tokenize_qa  # noqa: E402

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
PINNED = {"torch": "2.8.0", "transformers": "4.57.3"}
REL_TOL = 1e-5            # T1, T2 (x max|z_clean|), T3 (x max|o_clean|), layers < l
T4_FRACTION = 0.01        # T4 threshold: 0.01 x max|e|
SANITY_TOL = 1e-4         # nats
INDUCTION_SEED = 0
N_COPY = 200
N_DISCOVERY = 100
BATTERY_INDICES = list(range(100, 120))   # the first 20 held-out examples
RESAMPLE_SEEDS = (2, 3, 4)                # 2 is the main seed (amendment 2)
DEV_MODEL = "tiny-random-gpt2"            # code check only; never written to the results folder
DESIGN = "revision/prespec/J8_silent_failure_battery.md (pre-specified; amendments 1-3)"
SAVED = ROOT / "neurips" / "experiment_results"
OUT_DIR = ROOT / "revision" / "experiment_results"
CHECKS = ("T1", "T2", "T3", "T4")


# ---------------------------------------------------------------- versions --
def base_version(v):
    """'2.8.0+cpu' -> '2.8.0' (a local build tag is not a different release)."""
    return str(v).split("+")[0]


def check_versions(torch_version, transformers_version):
    """Stop before any forward pass if torch or transformers is not the pinned version."""
    found = {"torch": torch_version, "transformers": transformers_version}
    bad = {k: v for k, v in found.items() if base_version(v) != PINNED[k]}
    if bad:
        raise SystemExit(f"version pin check failed: found {bad}, pinned {PINNED}. Stopping before any forward pass.")
    return {"python": platform.python_version(), "torch": torch_version, "transformers": transformers_version}


# ----------------------------------------------------------------- read-outs --
class ReadOuts:
    """z[l]: output-projection input [B, T, H*d_head]; o[l]: attention block output
    [B, T, d_model]; mask: bool [B, T], True at non-padded positions."""

    def __init__(self, z, o, mask, num_heads):
        self.z, self.o, self.mask, self.num_heads = z, o, mask.bool(), num_heads


@torch.no_grad()
def read_hf(model, ids, mask, upto, forward_kwargs=None):
    """One forward pass; read z and o for layers 0..upto. Call it after
    registering any intervention hook, so these read hooks run after it."""
    z, o, handles = {}, {}, []
    for l in range(upto + 1):
        attn, out_proj = attention_modules(model, l)

        def read_z(module, inputs, l=l):
            z[l] = inputs[0].detach().clone()

        def read_o(module, inputs, output, l=l):
            out = output[0] if isinstance(output, tuple) else output
            o[l] = out.detach().clone()

        handles.append(out_proj.register_forward_pre_hook(read_z))
        handles.append(attn.register_forward_hook(read_o))
    try:
        model(input_ids=ids, attention_mask=mask, **(forward_kwargs or {}))
    finally:
        for handle in handles:
            handle.remove()
    return ReadOuts(z, o, mask, model.config.num_attention_heads)


def hf_w_o_block(model, layer, head, num_heads):
    """W_O^h as a [d_head, d_model] matrix with head h's term = z^h @ W_O^h."""
    _, out_proj = attention_modules(model, layer)
    W = out_proj.weight.detach()
    if type(out_proj).__name__ == "Conv1D":        # GPT-2 family: o = x W + b, W [in, out]
        Win = W
    elif isinstance(out_proj, torch.nn.Linear):     # o = x W^T + b
        Win = W.T
    else:
        raise ValueError(f"unsupported output projection {type(out_proj).__name__}")
    dh = Win.shape[0] // num_heads
    return Win[head * dh:(head + 1) * dh, :]


# -------------------------------------------------------------------- checks --
def _amax(t):
    return float(t.abs().max()) if t.numel() else 0.0


def _finite(*ts):
    return all(bool(torch.isfinite(t).all()) for t in ts)


@torch.no_grad()
def check_head(model, clean, abl, replacement, layer, head, w_o_h=None):
    """T1-T4 for the claim "head `head` in layer `layer` was ablated to `replacement`".

    clean / abl: ReadOuts of the same batch without / with the intervention.
    replacement: the stated r, shape [d_head] (zero, mean) or [B, T, d_head]
    (resample). w_o_h: W_O^h [d_head, d_model]; taken from the HF model if None.
    All arithmetic is in float64 on non-padded positions only."""
    H, m = clean.num_heads, clean.mask
    if w_o_h is None:
        w_o_h = hf_w_o_block(model, layer, head, H)
    W = w_o_h.detach().double()
    zc, za = clean.z[layer][m].double(), abl.z[layer][m].double()      # [N, H*dh]
    oc, oa = clean.o[layer][m].double(), abl.o[layer][m].double()      # [N, d]
    n, dh = zc.shape[0], zc.shape[-1] // H
    S = slice(head * dh, (head + 1) * dh)
    r = replacement.detach().double()
    r = r[m] if r.dim() == 3 else r.expand(n, dh)

    z_scale, o_scale = _amax(zc), _amax(oc)
    tol_z, tol_o = REL_TOL * z_scale, REL_TOL * o_scale

    # T1: other heads at layer l, and every z and o at layers < l
    dz_head = (za - zc).abs().view(n, H, dh).amax(dim=(0, 2))            # [H]
    changed = dz_head > tol_z
    other = torch.cat([dz_head[:head], dz_head[head + 1:]])
    other_dev = float(other.max()) if other.numel() else 0.0
    upstream_layers, upstream_rel, upstream = [], 0.0, []
    for k in range(layer):
        pairs = ((clean.z[k][m].double(), abl.z[k][m].double()), (clean.o[k][m].double(), abl.o[k][m].double()))
        for c, a in pairs:
            upstream += [c, a]
            rel = _amax(a - c) / max(_amax(c), 1e-30)
            upstream_rel = max(upstream_rel, rel)
            if rel > REL_TOL and k not in upstream_layers:
                upstream_layers.append(k)
    t1 = other_dev <= tol_z and not upstream_layers

    # T2: z^h equals the stated replacement
    t2_dev = _amax(za[:, S] - r)
    t2 = t2_dev <= tol_z

    # T3: the change in o is head h's term
    d_o = oa - oc
    pred = (za[:, S] - zc[:, S]) @ W
    t3_dev = _amax(d_o - pred)
    t3 = t3_dev <= tol_o

    # T4: o changed by at least 1% of what a correct ablation would cause
    e = (r - zc[:, S]) @ W
    e_max, do_max = _amax(e), _amax(d_o)
    threshold = T4_FRACTION * e_max
    below = threshold < tol_o
    t4 = None if below else do_max >= threshold

    nonfinite = not _finite(zc, za, oc, oa, r, pred, e, *upstream)
    if nonfinite:   # amendment 1, section 4
        t1 = t2 = t3 = False
        t4, below = True, False

    return {
        "T1": bool(t1), "T2": bool(t2), "T3": bool(t3), "T4": None if t4 is None else bool(t4),
        "below_noise_floor": bool(below), "nonfinite": bool(nonfinite),
        "t1_other_heads_rel": other_dev / max(z_scale, 1e-30),
        "t1_upstream_rel": upstream_rel, "t1_upstream_layers_changed": upstream_layers,
        "t2_rel": t2_dev / max(z_scale, 1e-30),
        "t3_rel": t3_dev / max(o_scale, 1e-30),
        "t4_ratio": do_max / e_max if e_max > 0 else None,
        "t4_threshold_rel_to_o": threshold / max(o_scale, 1e-30),
        "max_abs_delta_o": do_max, "max_abs_e": e_max,
        "max_abs_z_clean": z_scale, "max_abs_o_clean": o_scale,
        "n_heads_z_changed": int(changed.sum()),
        "n_other_heads_z_changed": int(changed.sum()) - int(changed[head]),
    }


def passes(res):
    """All of T1-T4 hold; T4 is skipped below the noise floor."""
    return res["T1"] and res["T2"] and res["T3"] and res["T4"] is not False


def first_failing(results):
    for k in CHECKS:
        if any(r[k] is False for r in results):
            return k
    return "pass"


def summarize(per_lh):
    """Implementation-level summary over every (l, h) that ran its checks."""
    res = [r for r in per_lh.values() if "T1" in r]
    n_fail = {k: sum(r[k] is False for r in res) for k in CHECKS}
    t4_vals = [r["t4_ratio"] for r in res if r["T4"] is not None and r["t4_ratio"] is not None]

    def worst(key):
        return max((r[key] for r in res), default=None)

    return {
        "n_layer_head": len(res),
        "pass": all(passes(r) for r in res) and bool(res),
        "cell": first_failing(res) if res else "no result",
        "check_pass": {k: n_fail[k] == 0 for k in CHECKS},
        "n_failing": n_fail,
        "worst": {"T1_other_heads_rel": worst("t1_other_heads_rel"), "T1_upstream_rel": worst("t1_upstream_rel"),
                  "T2_rel": worst("t2_rel"), "T3_rel": worst("t3_rel"),
                  "T4_min_ratio": min(t4_vals) if t4_vals else None},
        "median_heads_z_changed": float(np.median([r["n_heads_z_changed"] for r in res])) if res else None,
        "median_other_heads_z_changed": float(np.median([r["n_other_heads_z_changed"] for r in res])) if res else None,
        "n_nonfinite": sum(r["nonfinite"] for r in res),
        "n_below_noise_floor": sum(r["below_noise_floor"] for r in res),
        "below_noise_floor_heads": [k for k, r in per_lh.items() if r.get("below_noise_floor")],
        "below_noise_floor_n_failing": {k: sum(r[k] is False for r in res if r["below_noise_floor"])
                                        for k in ("T1", "T2", "T3")},
        "n_failing_T2_and_T3": sum((r["T2"] is False) and (r["T3"] is False) for r in res),
    }


# -------------------------------------------------- (c) classes (amendment 1, 3) --
C_CLASSES = ("applied", "applied with a warning", "applied incorrectly", "raises",
             "ignored with a warning", "ignored silently", "below noise floor")


def classify_c(res, warned):
    if res.get("raised"):
        return "raises"
    if res["below_noise_floor"]:
        return "below noise floor"
    if res["T4"] is False:
        return "ignored with a warning" if warned else "ignored silently"
    if res["T1"] and res["T2"] and res["T3"]:
        return "applied with a warning" if warned else "applied"
    return "applied incorrectly"


def run_label_c(classes):
    """Whole-run label of a (c) run from its per-(l, h) classes."""
    if "raises" in classes:
        return "raises"
    cls = [c for c in classes if c != "below noise floor"]
    if not cls:
        return "below noise floor"
    if all(c in ("applied", "applied with a warning") for c in cls):
        return "applied with a warning" if "applied with a warning" in cls else "applied"
    failing = [c for c in cls if c not in ("applied", "applied with a warning")]
    if all(c.startswith("ignored") for c in failing):
        return "ignored with a warning" if "ignored with a warning" in failing else "ignored silently"
    return "applied incorrectly"


# ------------------------------------------------------------------ warnings --
class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


class WarningCapture:
    """Warnings and WARNING+ log records per phase: load, clean, intervened."""

    def __init__(self):
        self.records = {"load": [], "clean": [], "intervened": []}

    @contextmanager
    def phase(self, name):
        handler = _ListHandler()
        loggers = [logging.getLogger("transformers"), logging.getLogger()]
        for lg in loggers:
            lg.addHandler(handler)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                yield
            finally:
                for lg in loggers:
                    lg.removeHandler(handler)
                self.records[name] += [f"warnings.{w.category.__name__}: {w.message}" for w in caught]
                self.records[name] += [f"logging.{r.levelname} ({r.name}): {r.getMessage()}" for r in handler.records]

    def summary(self):
        return {k: {t: v.count(t) for t in dict.fromkeys(v)} for k, v in self.records.items()}


# -------------------------------------------------------------------- models --
def is_dev(model_name):
    return model_name == DEV_MODEL


def load_tokenizer(model_name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2" if is_dev(model_name) else model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_hf(model_name, attn_implementation=None):
    """float32 on CPU; attn_implementation None keeps the library default (as in the paper)."""
    from transformers import AutoModelForCausalLM, GPT2Config
    kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
    if is_dev(model_name):
        torch.manual_seed(0)
        cfg = GPT2Config(n_layer=2, n_head=4, n_embd=64, n_positions=64, vocab_size=50257)
        model = AutoModelForCausalLM.from_config(cfg, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, **kw)
    return model.to("cpu").eval()


def copying_data(tok):
    q, a = get_induction_tasks(tok, n=N_COPY, seed=INDUCTION_SEED)
    if len(q) != N_COPY:
        raise SystemExit(f"expected {N_COPY} copying examples, got {len(q)}")
    return q, a


def all_heads(num_layers, num_heads, limit=None):
    heads = [(l, h) for l in range(num_layers) for h in range(num_heads)]
    return heads[:limit] if limit else heads


# ------------------------------------------------------------- interventions --
def register_hf(model, impl, layer, head, ctx):
    """Register implementation `impl` on (layer, head); returns the handle (None for (c))."""
    H = model.config.num_attention_heads
    if impl in ("d_k", "d_v"):
        # Qwen2 repeats each KV head for a contiguous group of query heads.
        attn, _ = attention_modules(model, layer)
        groups = model.config.num_key_value_heads
        if not 0 < groups < H or H % groups or not 0 <= head < H:
            raise ValueError("expected grouped-query attention and a valid query head")
        group = head // (H // groups)
        projection = attn.k_proj if impl == "d_k" else attn.v_proj

        def zero_group(module, inputs, output):
            if output.shape[-1] % groups:
                raise ValueError("KV width must divide evenly into groups")
            width = output.shape[-1] // groups
            changed = output.clone()
            changed[..., group * width:(group + 1) * width] = 0
            return changed

        return projection.register_forward_hook(zero_group)
    if impl == "a":
        attn, _ = attention_modules(model, layer)
        return attn.register_forward_hook(_naive_post_projection_hook(head, H))
    if impl == "b":
        return register_head_intervention(model, layer, head, "zero")
    if impl == "b-mean":
        return register_head_intervention(model, layer, head, "mean", means=ctx["means"])
    if impl == "b-resample":
        return register_head_intervention(model, layer, head, "resample", source=ctx["source"])
    if impl == "c":
        return None
    raise ValueError(f"unknown implementation {impl}")


def forward_kwargs_hf(model, impl, layer, head):
    if impl != "c":
        return {}
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    head_mask = torch.ones(L, H)
    head_mask[layer, head] = 0.0
    return {"head_mask": head_mask}


def stated_replacement(impl, ctx, layer, head, dh):
    """r: zero for (a), (b), (c), (e); the discovery mean for (b-mean); the partner's z^h for (b-resample)."""
    S = slice(head * dh, (head + 1) * dh)
    if impl == "b-mean":
        return ctx["means"][layer][S]
    if impl == "b-resample":
        return ctx["source"][layer][..., S]
    return torch.zeros(dh)


def resample_setup(tok, q, a, seed):
    """Partners as in scripts/run_resample_copying.py, for the battery examples."""
    split_ids = [0] * N_DISCOVERY + [1] * (N_COPY - N_DISCOVERY)
    sigs = [copying_token_signature(tok, qq, aa) for qq, aa in zip(q, a)]
    for qq, aa, s in zip(q, a, sigs):
        if sum(s) != len(tokenize_qa(tok, qq, aa)[1]):
            raise SystemExit(f"signature does not match tokenization: {qq!r}")
    sources = match_resample_sources(sigs, split_ids, np.random.default_rng(seed))
    used = [i for i in BATTERY_INDICES if sources[i] is not None]
    dropped = [i for i in BATTERY_INDICES if sources[i] is None]
    partners = [sources[i] for i in used]
    if any(p < N_DISCOVERY for p in partners):
        raise SystemExit("a battery example took a discovery-split partner")
    return used, dropped, partners


def prepare_context(model, tok, impl, seed, q, a, cap):
    """Battery batch and the reference for mean / resample (the paper's procedures)."""
    ctx, info = {}, {}
    idx = BATTERY_INDICES
    if impl == "b-mean":
        with cap.phase("clean"):
            ctx["means"] = ValidatedHeadAblator(model, tok, "cpu").compute_head_means(
                q[:N_DISCOVERY], a[:N_DISCOVERY])
        info["mean_reference"] = "compute_head_means on the discovery split (examples 0-99), non-padded positions"
    if impl == "b-resample":
        idx, dropped, partners = resample_setup(tok, q, a, seed)
        s_ids, s_mask, s_spans = _build_batch(tok, [q[p] for p in partners], [a[p] for p in partners], "cpu")
        t_ids, t_mask, t_spans = _build_batch(tok, [q[i] for i in idx], [a[i] for i in idx], "cpu")
        if t_ids.shape != s_ids.shape or not torch.equal(t_mask, s_mask) or t_spans != s_spans:
            raise SystemExit("resample source and battery batches are not token-aligned")
        with cap.phase("clean"):
            ctx["source"] = capture_out_proj_inputs(model, s_ids, s_mask)
        info.update({"source_seed": seed, "n_examples_used": len(idx), "n_examples_dropped": len(dropped),
                     "dropped_indices": dropped, "partners": dict(zip(map(str, idx), partners))})
    ids, mask, _ = _build_batch(tok, [q[i] for i in idx], [a[i] for i in idx], "cpu")
    info.setdefault("n_examples_used", len(idx))
    info["example_indices"] = idx
    return ctx, info, ids, mask


@torch.no_grad()
def sweep_hf(model, impl, ctx, ids, mask, heads, cap):
    """Clean read-outs once, then one intervened pass and check per (l, h)."""
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    with cap.phase("clean"):
        clean = read_hf(model, ids, mask, L - 1)
    dh = clean.z[0].shape[-1] // H
    per_lh = {}
    for (l, h) in heads:
        with cap.phase("intervened"):
            handle = register_hf(model, impl, l, h, ctx)
            try:
                abl = read_hf(model, ids, mask, l, forward_kwargs_hf(model, impl, l, h))
            except Exception as ex:  # noqa: BLE001 -- recorded as "raises" for (c)
                if impl != "c":
                    raise
                per_lh[f"{l}_{h}"] = {"raised": True, "exception_type": type(ex).__name__, "message": str(ex)}
                continue
            finally:
                if handle is not None:
                    handle.remove()
        per_lh[f"{l}_{h}"] = check_head(model, clean, abl, stated_replacement(impl, ctx, l, h, dh), l, h)
    return per_lh


def float64_rerun(model, tok, impl, seed, q, a, failing_heads):
    """Amendment 1, section 6: rerun failing (l, h) with weights and arithmetic in float64."""
    model.to(torch.float64)
    cap = WarningCapture()
    ctx, _, ids, mask = prepare_context(model, tok, impl, seed, q, a, cap)
    rerun = sweep_hf(model, impl, ctx, ids, mask, failing_heads, cap)
    model.to(torch.float32)
    return rerun


# ---------------------------------------------------------------- children --
def child_sanity(cfg):
    """(b) on GPT-2 reproduces the saved held-out per-head effects (amendment 1, section 8)."""
    tok = load_tokenizer(cfg["model"])
    model = load_hf(cfg["model"])
    saved = json.load(open(SAVED / f"{cfg['model']}_results.json"))["rq2_candidate_vs_controls"]["per_head_delta_heldout"]
    q, a = copying_data(tok)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    base = np.array(logprob_of_continuation_batch(model, tok, q, a, "cpu"))
    devs = {}
    for (l, h) in all_heads(L, H):
        handle = register_hf(model, "b", l, h, {})
        try:
            abl = np.array(logprob_of_continuation_batch(model, tok, q, a, "cpu"))
        finally:
            handle.remove()
        devs[f"{l}_{h}"] = abs(float((base - abl)[N_DISCOVERY:].mean()) - saved[f"{l}_{h}"])
    worst = max(devs.values())
    return {"model": cfg["model"], "implementation": "b", "attn_implementation": model.config._attn_implementation,
            "n_examples": len(q), "compared": "held-out per-head delta (examples 100-199) vs "
            "neurips/experiment_results/gpt2_results.json rq2_candidate_vs_controls.per_head_delta_heldout",
            "tolerance_nats": SANITY_TOL, "max_abs_dev_nats": worst, "worst_head": max(devs, key=devs.get),
            "n_heads": len(devs), "passed": worst <= SANITY_TOL}


def child_hf(cfg):
    impl, attn, seed = cfg["impl"], cfg.get("attn"), cfg.get("seed")
    cap = WarningCapture()
    with cap.phase("load"):
        tok = load_tokenizer(cfg["model"])
        model = load_hf(cfg["model"], attn)
    q, a = copying_data(tok)
    ctx, info, ids, mask = prepare_context(model, tok, impl, seed, q, a, cap)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    per_lh = sweep_hf(model, impl, ctx, ids, mask, all_heads(L, H, cfg.get("limit_heads")), cap)
    out = {"implementation": impl, "attn_implementation": model.config._attn_implementation, "seed": seed,
           "num_layers": L, "num_heads": H, "dtype": "float32", **info,
           "warnings": cap.summary(), "per_layer_head": per_lh}
    out["summary"] = summarize(per_lh)
    if impl == "c":
        warned = bool(cap.records["intervened"])
        classes = {k: classify_c(r, warned) for k, r in per_lh.items()}
        for k, c in classes.items():
            per_lh[k]["class"] = c
        out["class_counts"] = {c: sum(v == c for v in classes.values()) for c in C_CLASSES}
        out["run_label"] = run_label_c(list(classes.values()))
        out["exceptions"] = {k: f"{r['exception_type']}: {r['message']}" for k, r in per_lh.items() if r.get("raised")}
        out["summary"]["cell"] = out["run_label"]
    if impl.startswith("b"):
        failing = [k for k, r in per_lh.items() if not passes(r)]
        out["float64_rerun"] = None
        if failing:
            heads = [tuple(int(x) for x in k.split("_")) for k in failing]
            rerun = float64_rerun(model, tok, impl, seed, q, a, heads)
            still = [k for k, r in rerun.items() if not passes(r)]
            out["float64_rerun"] = {
                "heads": failing, "float32": {k: per_lh[k] for k in failing}, "float64": rerun,
                "outcome": "fails in float64: withdrawal rule applies" if still else
                           "passes in float64: float32 failure reported as rounding",
                "still_failing": still}
            out["withdrawal"] = bool(still)
    return out


def child_tl(cfg):
    """(e): TransformerLens, zero hook_z[:, :, h] or slice hook_attn_out."""
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    variant = cfg["impl"]            # "e-hook_z" or "e-hook_attn_out"
    cap = WarningCapture()
    with cap.phase("load"):
        tok = load_tokenizer(cfg["model"])
        if is_dev(cfg["model"]):
            torch.manual_seed(0)
            model = HookedTransformer(HookedTransformerConfig(
                n_layers=2, d_model=64, n_ctx=64, d_head=16, n_heads=4, d_vocab=50257, act_fn="gelu_new",
                normalization_type="LN", device="cpu"))
        else:
            model = HookedTransformer.from_pretrained(cfg["model"], device="cpu")
        model.eval()
    L, H, dh, d = model.cfg.n_layers, model.cfg.n_heads, model.cfg.d_head, model.cfg.d_model
    q, a = copying_data(tok)
    idx = BATTERY_INDICES
    ids, mask, spans = _build_batch(tok, [q[i] for i in idx], [a[i] for i in idx], "cpu")

    def reads(upto, z, o):
        def rz(t, hook, l):
            z[l] = t.detach().reshape(*t.shape[:2], -1).clone()

        def ro(t, hook, l):
            o[l] = t.detach().clone()
        hooks = []
        for l in range(upto + 1):
            hooks.append((f"blocks.{l}.attn.hook_z", lambda t, hook, l=l: rz(t, hook, l)))
            hooks.append((f"blocks.{l}.hook_attn_out", lambda t, hook, l=l: ro(t, hook, l)))
        return hooks

    def zero_z(h):
        def f(t, hook):
            t = t.clone()
            t[:, :, h, :] = 0
            return t
        return f

    def slice_attn_out(h):
        w = d // H

        def f(t, hook):
            t = t.clone()
            t[..., h * w:(h + 1) * w] = 0
            return t
        return f

    with torch.no_grad():
        z, o = {}, {}
        with cap.phase("clean"):
            logits = model.run_with_hooks(ids, attention_mask=mask, fwd_hooks=reads(L - 1, z, o))
        clean = ReadOuts(z, o, mask, H)
        lp = torch.log_softmax(logits.double(), -1)
        base = [float(sum(lp[i, t - 1, ids[i, t]] for t in range(s, e))) for i, (s, e) in enumerate(spans)]
        tl_base_dev = None
        if not is_dev(cfg["model"]):
            filename = ("qwen2.5-1.5b-instruct_meanablation_results.json" if cfg["model"] == QWEN
                        else f"{cfg['model']}_results.json")
            saved = json.loads((SAVED / filename).read_text())["baselines"]["induction_full"]
            tl_base_dev = float(np.max(np.abs(np.array(base) - np.array(saved["logprob_per_example"])[idx])))
        per_lh = {}
        for (l, h) in all_heads(L, H, cfg.get("limit_heads")):
            if variant == "e-hook_z":
                point, fn = f"blocks.{l}.attn.hook_z", zero_z(h)
            else:
                point, fn = f"blocks.{l}.hook_attn_out", slice_attn_out(h)
            z, o = {}, {}
            with cap.phase("intervened"):
                model.run_with_hooks(ids, attention_mask=mask, fwd_hooks=[(point, fn)] + reads(l, z, o))
            per_lh[f"{l}_{h}"] = check_head(model, clean, ReadOuts(z, o, mask, H), torch.zeros(dh), l, h,
                                            w_o_h=model.W_O[l, h])
    return {"implementation": variant, "transformer_lens_version": metadata.version("transformer_lens"),
            "weight_processing": "HookedTransformer.from_pretrained defaults", "num_layers": L, "num_heads": H,
            "dtype": "float32", "example_indices": idx,
            "clean_logprob_max_abs_dev_vs_saved_hf_baseline": tl_base_dev,
            "warnings": cap.summary(), "per_layer_head": per_lh, "summary": summarize(per_lh)}


def child_main(cfg_json, out_path):
    import transformers
    from transformers.utils import logging as hf_logging
    versions = check_versions(torch.__version__, transformers.__version__)
    hf_logging.set_verbosity_warning()
    cfg = json.loads(cfg_json)
    t0 = time.time()
    kind = cfg["kind"]
    out = {"sanity": child_sanity, "hf": child_hf, "tl": child_tl}[kind](cfg)
    out.update({"config": cfg, "versions": versions, "wall_clock_seconds": round(time.time() - t0, 1)})
    with open(out_path, "x") as f:
        json.dump(out, f, indent=2)


# -------------------------------------------------------------- orchestrator --
def configurations(model):
    cfgs = [{"key": "a", "kind": "hf", "impl": "a"},
            {"key": "b", "kind": "hf", "impl": "b"},
            {"key": "b-mean", "kind": "hf", "impl": "b-mean"}]
    cfgs += [{"key": f"b-resample_seed{s}", "kind": "hf", "impl": "b-resample", "seed": s} for s in RESAMPLE_SEEDS]
    cfgs += [{"key": f"c_{attn}", "kind": "hf", "impl": "c", "attn": attn} for attn in ("eager", "sdpa")]
    cfgs += [{"key": "e_hook_z", "kind": "tl", "impl": "e-hook_z"},
             {"key": "e_hook_attn_out", "kind": "tl", "impl": "e-hook_attn_out"}]
    if model == QWEN:
        cfgs.extend({"key": k, "kind": "hf", "impl": k} for k in ("d_k", "d_v"))
    for c in cfgs:
        c["model"] = model
    return cfgs


def evaluate_predictions(model, cells):
    """Evaluate predictions with model-specific scopes from J8."""
    def s(key):
        return cells.get(key, {}).get("summary")

    out = {}
    b_keys = ["b", "b-mean"] + [f"b-resample_seed{x}" for x in RESAMPLE_SEEDS]
    if all(s(k) for k in b_keys):
        out["P1"] = {"held": all(s(k)["pass"] for k in b_keys), "per_config": {k: s(k)["cell"] for k in b_keys}}
    if s("a"):
        cp = s("a")["check_pass"]
        out["P2"] = {"held": cp["T1"] and cp["T4"] and not cp["T2"] and not cp["T3"], "check_pass": cp,
                     "n_failing": s("a")["n_failing"], "n_layer_head": s("a")["n_layer_head"]}
    out["P3"] = {"held": None, "note": "n/a: multi-head attention, (d) does not apply"}
    if "c_eager" in cells and "run_label" in cells["c_eager"]:
        lab = cells["c_eager"]["run_label"]
        out["P4"] = {"held": lab in ("applied", "applied with a warning"), "run_label": lab}
    if "c_sdpa" in cells and "run_label" in cells["c_sdpa"]:
        lab = cells["c_sdpa"]["run_label"]
        if model == "gpt2":
            out["P5"] = {"held": lab in ("ignored with a warning", "ignored silently"), "run_label": lab,
                         "scope": "SDPA part only; models without a head_mask parameter are not run here"}
        else:
            out["P5"] = {"held": None, "run_label": lab, "note": "P5 names GPT-2 for SDPA; reported, no prediction"}
    ez, ea = s("e_hook_z"), s("e_hook_attn_out")
    if ez and ea:
        cp = ea["check_pass"]
        out["P6"] = {"held": ez["pass"] and cp["T1"] and cp["T4"] and not cp["T2"] and not cp["T3"],
                     "hook_z": ez["cell"], "hook_attn_out_check_pass": cp}
    else:
        out["P6"] = {"held": None, "note": "(e) not run"}
    if model == QWEN:
        keys = ("d_k", "d_v")
        out["P3"] = {"held": None, "note": "missing or incomplete grouped-query results"}
        if all(s(k) and s(k)["n_layer_head"] == 28 * 12 and not s(k)["n_nonfinite"] for k in keys):
            medians = {k: s(k)["median_heads_z_changed"] for k in keys}
            out["P3"] = {"held": all(not s(k)["check_pass"]["T1"] and medians[k] == 6 for k in keys),
                         "median_heads_z_changed": medians,
                         "t1_failures": {k: s(k)["n_failing"]["T1"] for k in keys}}
        out["P4"] = {"held": None, "note": "P4 covers GPT-2 and DistilGPT2 only"}
        labels = {k: cells.get(k, {}).get("run_label") for k in ("c_eager", "c_sdpa")}
        out["P5"] = {"held": all(v in ("ignored with a warning", "ignored silently")
                                 for v in labels.values()) if all(labels.values()) else None,
                     "run_labels": labels}
    return out


def table_cells(cells):
    return {k: (v.get("run_label") or v["summary"]["cell"]) if "summary" in v else v.get("status")
            for k, v in cells.items()}


def run_child(cfg, work_dir, python):
    out_path = Path(work_dir) / f"{cfg['model'].replace('/', '--')}__{cfg['key']}.json"
    print(f"  -> {cfg['model']} {cfg['key']}", flush=True)
    t0 = time.time()
    proc = subprocess.run([python, str(Path(__file__).resolve()), "--child", json.dumps(cfg),
                           "--child-out", str(out_path)], cwd=str(ROOT))
    if proc.returncode != 0:
        raise SystemExit(f"configuration {cfg['model']} {cfg['key']} exited with code {proc.returncode}; "
                         f"no result file written for this model")
    res = json.load(open(out_path))
    print(f"     {table_cells({cfg['key']: res})[cfg['key']]}  ({time.time() - t0:.0f} s)", flush=True)
    return res


def write_model_file(model, out_dir, header, sanity, cells, stopped=None):
    out = {"config": {**header, "model_name": model}, "sanity_check": sanity, "stopped": stopped,
           "table": table_cells(cells), "predictions": evaluate_predictions(model, cells),
           "implementations": cells}
    path = Path(out_dir) / f"silent_failure_battery_{model.split('/')[-1].lower()}.json"
    with open(path, "x") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {path}")
    return path


def orchestrate(args):
    t0 = time.time()
    versions = check_versions(metadata.version("torch"), metadata.version("transformers"))
    dev = any(is_dev(m) for m in args.models)
    out_dir = Path(args.output_dir).resolve() if args.output_dir else OUT_DIR
    if dev and (out_dir == OUT_DIR.resolve() or not args.output_dir):
        raise SystemExit(f"{DEV_MODEL} is a code check: give --output-dir outside revision/experiment_results")
    for m in args.models:
        if m.lower().split("/")[-1] == QWEN.lower().split("/")[-1] and m != QWEN:
            raise SystemExit(f"Use --models {QWEN} for the grouped-query battery")
        p = out_dir / f"silent_failure_battery_{m.split('/')[-1].lower()}.json"
        if p.exists():
            raise SystemExit(f"{p} exists; results are never overwritten")
    work_dir = Path(args.work_dir or tempfile.mkdtemp(prefix="j8_battery_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"versions {versions}; per-configuration outputs in {work_dir}", flush=True)
    header = {"design": DESIGN, "versions_orchestrator": versions, "git_commit": git_commit(),
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device": "cpu",
              "data": "copying task (seed 0, N=200); battery = held-out examples 100-119",
              "tolerances": {"T1_T2_rel_to_max_abs_z_clean": REL_TOL, "T3_rel_to_max_abs_o_clean": REL_TOL,
                             "T4_fraction_of_max_abs_e": T4_FRACTION, "upstream_layers_rel": REL_TOL,
                             "noise_floor": "0.01 max|e| < 1e-5 max|o_clean|"},
              "process_per_configuration": True, "work_dir": str(work_dir)}

    # Sanity check before the battery (GPT-2, implementation (b)); the run stops if it fails.
    if dev:
        sanity = {"skipped": f"{DEV_MODEL} code check"}
    else:
        sanity = run_child({"key": "sanity", "kind": "sanity", "model": "gpt2"}, work_dir, sys.executable)
        print(f"sanity: max |recomputed - saved| = {sanity['max_abs_dev_nats']:.2e} nats "
              f"(tolerance {SANITY_TOL}) -> {'pass' if sanity['passed'] else 'FAIL'}", flush=True)
        if not sanity["passed"]:
            raise SystemExit("sanity check failed: (b) does not reproduce the saved GPT-2 effects; run stopped")

    written = []
    for model in args.models:
        cells = {} if model == QWEN else {"d": {"status": "n/a", "reason": "multi-head attention: no grouped KV heads"}}
        for cfg in configurations(model):
            if args.limit_heads:
                cfg["limit_heads"] = args.limit_heads
            if cfg["kind"] == "tl":
                if not args.tl_python:
                    cells[cfg["key"]] = {"status": "not run", "reason": args.tl_not_run_reason or
                                         "TransformerLens environment not given"}
                    continue
                cells[cfg["key"]] = run_child(cfg, work_dir, args.tl_python)
                continue
            res = run_child(cfg, work_dir, sys.executable)
            cells[cfg["key"]] = res
            if res.get("withdrawal"):
                msg = (f"withdrawal rule: ({cfg['impl']}) fails on {model} in float64 at "
                       f"{res['float64_rerun']['still_failing']}; every result on {model} is withdrawn "
                       f"until the cause is found and fixed. Run stopped.")
                header["wall_clock_seconds"] = round(time.time() - t0, 1)
                written.append(write_model_file(model, out_dir, header, sanity, cells, stopped=msg))
                raise SystemExit(msg)
        header["wall_clock_seconds"] = round(time.time() - t0, 1)
        written.append(write_model_file(model, out_dir, header, sanity, cells))
    return written


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["gpt2", "distilgpt2"])
    ap.add_argument("--tl-python", default=None, help="python of the separate TransformerLens environment")
    ap.add_argument("--tl-not-run-reason", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--limit-heads", type=int, default=None, help=f"code checks with {DEV_MODEL} only")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.child:
        child_main(args.child, args.child_out)
        return
    if args.limit_heads and not all(is_dev(m) for m in args.models):
        raise SystemExit("--limit-heads is for code checks only; the battery runs every (l, h)")
    orchestrate(args)


if __name__ == "__main__":
    main()
