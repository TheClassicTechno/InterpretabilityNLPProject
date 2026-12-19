#!/usr/bin/env python3
"""Build claim_map.csv and tables/*.tex from result JSON files only.

Every number the paper uses must appear in claim_map.csv with its source file
and JSON path. Rerun after any new result; never edit the outputs by hand.
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision" / "experiment_results"
NEU = ROOT / "neurips" / "experiment_results"
HERE = Path(__file__).resolve().parent
ROWS = []


def get(path, dotted):
    d = json.load(open(path))
    for k in (dotted if isinstance(dotted, tuple) else dotted.split(".")):
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def claim(cid, desc, path, dotted, fmt="{:.3f}"):
    v = get(path, dotted)
    ROWS.append({"id": cid, "claim": desc, "value": fmt.format(v) if isinstance(v, (int, float)) else str(v),
                 "raw": v, "source": str(path.relative_to(ROOT)),
                 "json_path": "/".join(dotted) if isinstance(dotted, tuple) else dotted})
    return v


def derived(cid, desc, value, source, how, fmt="{:.3f}"):
    ROWS.append({"id": cid, "claim": desc, "value": fmt.format(value), "raw": value,
                 "source": source, "json_path": f"computed: {how}"})
    return value


MODELS = [("gpt2", "GPT-2"), ("distilgpt2", "DistilGPT2"), ("qwen2.5-1.5b-instruct", "Qwen2.5-1.5B")]

# ---- J5 decomposition ------------------------------------------------------------
dec_rows = []
for key, name in MODELS:
    p = REV / f"{key}_naive_hook_decomposition.json"
    s = claim(f"J5.{key}.self", f"{name}: median own-head signed share, scored position", p,
              "summary.self_signed_share_scored.median")
    o = claim(f"J5.{key}.other", f"{name}: median other-heads signed share, scored position", p,
              "summary.other_heads_signed_share_scored.median")
    b = claim(f"J5.{key}.bias", f"{name}: median bias signed share, scored position", p,
              "summary.bias_signed_share_scored.median")
    w = claim(f"J5.{key}.block", f"{name}: median W_O block ratio", p, "summary.weight_block_ratio.median")
    h = claim(f"J5.{key}.H", f"{name}: 1/H", p, "summary.one_over_H")
    per = get(p, "per_layer_head")
    n_maj = sum(v["self_signed_share_scored"] > 0.5 for v in per.values())
    derived(f"J5.{key}.n_self_gt_half", f"{name}: heads whose own share > 0.5", n_maj, str(p.relative_to(ROOT)),
            "count per_layer_head.*.self_signed_share_scored > 0.5", "{:d}")
    dec_rows.append((name, s, o, b, w, h, n_maj, len(per)))

# ---- R4 per-head ranges, naive vs correct (zero ablation) --------------------------
for key, name in MODELS[:2]:
    p = NEU / f"{key}_results.json"
    for kind in ("correct", "naive"):
        v = np.array(list(get(p, f"rq0_naive_vs_correct.per_head_delta_{kind}").values()), float)
        src = str(p.relative_to(ROOT))
        derived(f"R4.{key}.{kind}.min", f"{name} {kind}: min per-head delta (nats)", v.min(), src, "min")
        derived(f"R4.{key}.{kind}.max", f"{name} {kind}: max per-head delta (nats)", v.max(), src, "max")
        derived(f"R4.{key}.{kind}.sd", f"{name} {kind}: SD of per-head deltas", v.std(ddof=1), src, "sd (ddof=1)")
    claim(f"R0.{key}.r", f"{name}: naive vs correct Pearson r", p, "rq0_naive_vs_correct.pearson_r")

# ---- Qwen RQ0 (naive vs correct) and per-head ranges --------------------------------
pq = NEU / "qwen2.5-1.5b-instruct_meanablation_results.json"
claim("R0.qwen.r", "Qwen2.5: naive vs correct Pearson r", pq, "rq0_naive_vs_correct.pearson_r")
claim("R0.qwen.top5", "Qwen2.5: top-5 overlap naive vs correct", pq, "rq0_naive_vs_correct.top5_head_overlap", "{:d}")
for key, name in MODELS[:2]:
    claim(f"R0.{key}.top5", f"{name}: top-5 overlap naive vs correct", NEU / f"{key}_results.json",
          "rq0_naive_vs_correct.top5_head_overlap", "{:d}")
for kind in ("correct", "naive"):
    v = np.array(list(get(pq, f"rq0_naive_vs_correct.per_head_delta_{kind}").values()), float)
    src = str(pq.relative_to(ROOT))
    derived(f"R4.qwen.{kind}.min", f"Qwen2.5 {kind}: min per-head delta", v.min(), src, "min")
    derived(f"R4.qwen.{kind}.max", f"Qwen2.5 {kind}: max per-head delta", v.max(), src, "max")
    derived(f"R4.qwen.{kind}.sd", f"Qwen2.5 {kind}: SD per-head delta", v.std(ddof=1), src, "sd (ddof=1)")
for key, name in MODELS:
    p5 = REV / f"{key}_naive_hook_decomposition.json"
    claim(f"J5.{key}.bias_all", f"{name}: median bias share, all positions", p5, "summary.bias_signed_share_all.median")
    claim(f"J5.{key}.self_all", f"{name}: median own share, all positions", p5, "summary.self_signed_share_all.median")
    claim(f"J5.{key}.self_sq", f"{name}: median own squared-norm share, scored", p5, "summary.self_sqnorm_share_scored.median")

# ---- Figure 2: per-layer own share at the scored position -------------------------
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
(HERE / "figures").mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(3.25, 2.1))
for (key, name), mk in zip(MODELS, ("o", "s", "^")):
    per = get(REV / f"{key}_naive_hook_decomposition.json", "per_layer_mean")
    Ls = sorted(per, key=int)
    x = [(int(l) + 0.5) / len(Ls) for l in Ls]
    ax.plot(x, [per[l]["self_signed_share_scored"] for l in Ls], marker=mk, ms=3, lw=1, label=name)
ax.axhline(1 / 12, color="gray", ls="--", lw=0.8)
ax.text(0.99, 1 / 12 + 0.01, "$1/H$", ha="right", va="bottom", fontsize=7, color="gray")
ax.set_xlabel("relative layer depth", fontsize=8)
ax.set_ylabel("own-head share of\nremoved slice", fontsize=8)
ax.set_ylim(0, 0.3)
ax.tick_params(labelsize=7)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figures" / "own_share_by_layer.pdf")

# ---- J2 / J3 -------------------------------------------------------------------
p = REV / "gpt2_variable_length_copying.json"
claim("J2.gpt2.transfer", "GPT-2: held-out delta of original heads, variable length", p,
      "A_primary_transfer.candidate_heldout_delta")
claim("J2.gpt2.rand_p95", "GPT-2: random-set 95th percentile", p, "A_primary_transfer.random_p95")
for L in (3, 4, 5, 6):
    claim(f"J2.gpt2.L{L}", f"GPT-2: candidate delta at L={L}", p, f"A_primary_transfer.per_length.{L}.candidate_delta")
p = REV / "gpt2_position_mean_ablation.json"
claim("J3.zero_heads_under_posmean", "GPT-2: zero-selected heads under position mean", p,
      "r1_zero_selected_under_position_mean.heldout_delta")
claim("J3.zero_heads_under_posmean.p", "GPT-2: p vs random", p, "r1_zero_selected_under_position_mean.p_random")
claim("J3.posmean_selected", "GPT-2: position-mean-selected heads, held-out delta", p,
      "r2_position_mean_selected.heldout_delta")

# ---- J6 IOI circuit recovery (if present) ------------------------------------------
p6 = REV / "gpt2_ioi_circuit_recovery.json"
ioi_rows = []
if p6.exists():
    for m in ("naive", "zero", "mean", "resample"):
        a = claim(f"J6.{m}.auc", f"IOI {m}: AUC, 26 circuit heads", p6, f"metrics.{m}.primary_26.auc")
        lo, hi = get(p6, f"metrics.{m}.primary_26.auc_ci95")
        wl = claim(f"J6.{m}.auc_wl", f"IOI {m}: within-layer AUC", p6, f"metrics.{m}.primary_26.auc_within_layer")
        wlo, whi = get(p6, f"metrics.{m}.primary_26.auc_within_layer_ci95")
        pk = claim(f"J6.{m}.p_at_k", f"IOI {m}: precision at 26", p6, f"metrics.{m}.primary_26.precision_at_k")
        c9 = claim(f"J6.{m}.core_auc", f"IOI {m}: AUC, 9 core heads", p6, f"metrics.{m}.sensB_core9.auc")
        ioi_rows.append((m, a, lo, hi, wl, wlo, whi, pk, c9))
        claim(f"J6.{m}.sensA_auc", f"IOI {m}: AUC, 23 heads (no parentheses)", p6, f"metrics.{m}.sensA_23.auc")
        claim(f"J6.{m}.core_wl", f"IOI {m}: within-layer AUC, core 9", p6, f"metrics.{m}.sensB_core9.auc_within_layer")
        claim(f"J6.{m}.top10", f"IOI {m}: circuit heads in top 10", p6, f"metrics.{m}.primary_26.circuit_in_top10", "{:d}")
        if m != "naive":
            claim(f"J6.{m}.diff", f"IOI {m} minus naive AUC", p6, f"metrics.{m}.primary_26.auc_minus_naive")
            dlo, dhi = get(p6, f"metrics.{m}.primary_26.auc_minus_naive_ci95")
            derived(f"J6.{m}.diff_lo", f"IOI {m} minus naive AUC, CI low", dlo, str(p6.relative_to(ROOT)), "ci low")
            derived(f"J6.{m}.diff_hi", f"IOI {m} minus naive AUC, CI high", dhi, str(p6.relative_to(ROOT)), "ci high")


if p6.exists():
    pe = get(p6, "per_head_mean_effect.naive")
    top = sorted(pe, key=lambda h: abs(pe[h]), reverse=True)[:10]
    layers = sorted({int(h.split(".")[0]) for h in top})
    ROWS.append({"id": "J6.naive.top10_layers", "claim": "IOI naive: layers of its top-10 heads by |effect|",
                 "value": ",".join(map(str, layers)), "raw": layers, "source": str(p6.relative_to(ROOT)),
                 "json_path": "computed: top 10 of |per_head_mean_effect.naive|"})
    circ = set(get(p6, "sets.primary_26"))
    ROWS.append({"id": "J6.circuit_in_layers_7_8", "claim": "circuit heads in layers 7-8",
                 "value": str(sum(h.split(".")[0] in ("7", "8") for h in circ)), "raw": None,
                 "source": str(p6.relative_to(ROOT)), "json_path": "computed: sets.primary_26 in layers 7,8"})
    ROWS.append({"id": "J6.naive.top10_circuit", "claim": "IOI naive: circuit heads among its top 10",
                 "value": ",".join(h for h in top if h in circ), "raw": None,
                 "source": str(p6.relative_to(ROOT)), "json_path": "computed"})

# ---- J4 sequence control (if present) --------------------------------------------
p4 = REV / "qwen2.5-1.5b-instruct_sequence_control.json"
if p4.exists():
    claim("J4.qwen.n", "Qwen v2 sequence control: N", p4, "sequence_v2_baseline.n", "{:d}")
    claim("J4.qwen.acc", "Qwen v2 sequence baseline accuracy", p4, "sequence_v2_baseline.accuracy_mean")
    claim("J4.qwen.lp", "Qwen v2 sequence baseline log-prob", p4, "sequence_v2_baseline.logprob_mean")
    claim("J4.qwen.zero.S", "Qwen zero specificity vs v2 sequence", p4, "zero.candidate_specificity")
    claim("J4.qwen.zero.p", "Qwen zero p", p4, "zero.empirical_p_candidate_beats_random")
    claim("J4.qwen.mean.S", "Qwen mean specificity vs v2 sequence", p4, "mean.candidate_specificity")
    claim("J4.qwen.mean.p", "Qwen mean p", p4, "mean.empirical_p_candidate_beats_random")
p4g = REV / "gpt2_sequence_control_v2.json"
if p4g.exists():
    claim("J4.gpt2.zero.S", "GPT-2 zero specificity vs v2 sequence", p4g, "zero.candidate_specificity")
    claim("J4.gpt2.zero.p", "GPT-2 zero p", p4g, "zero.empirical_p_candidate_beats_random")

# ---- Appendix B: shares at the scored position vs all positions -------------------
appB = []
for key, name in MODELS:
    p5 = REV / f"{key}_naive_hook_decomposition.json"
    row = [name]
    for part in ("self_signed_share", "other_heads_signed_share", "bias_signed_share", "self_sqnorm_share"):
        for pos in ("scored", "all"):
            row.append(claim(f"B.{key}.{part}.{pos}", f"{name}: median {part}, {pos}", p5, f"summary.{part}_{pos}.median"))
    appB.append(row)
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Own} & \multicolumn{2}{c}{Others} & \multicolumn{2}{c}{Bias} & \multicolumn{2}{c}{Own, squared norm} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Model & scored & all & scored & all & scored & all & scored & all \\", r"\midrule"]
for r_ in appB:
    name, *v = r_
    cells = [("--" if name.startswith("Qwen") and 4 <= i <= 5 else f"{x:.3f}") for i, x in enumerate(v)]
    lines.append(name + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "tables" / "decomp_allpos.tex").write_text("\n".join(lines) + "\n")

# ---- Section 6: checks on the copying-task top 5 ------------------------------------
S6 = {}
def c6(cid, desc, path, dotted):
    S6[cid] = claim(cid, desc, path, dotted)
    return S6[cid]
for key, tag in (("gpt2", "gpt2"), ("distilgpt2", "distil"), ("qwen2.5-1.5b-instruct", "qwen")):
    pm = NEU / f"{key}_meanablation_results.json"
    c6(f"S6.{tag}.heldout", f"{tag}: zero-selected top-5 held-out delta (zero)", pm, "rq2_candidate_vs_controls.candidate_heldout_delta_mean")
    c6(f"S6.{tag}.rand_p95", f"{tag}: random 5-head sets, held-out p95", pm, "rq2_candidate_vs_controls.random_control_heldout_delta.p95")
    c6(f"S6.{tag}.lm_p95", f"{tag}: layer-matched sets, held-out p95", pm, "rq2_candidate_vs_controls.layer_matched_control_heldout_delta.p95")
    c6(f"S6.{tag}.p_rand", f"{tag}: p vs random", pm, "rq2_candidate_vs_controls.random_control_heldout_delta.empirical_p_candidate_beats_random")
    c6(f"S6.{tag}.p_lm", f"{tag}: p vs layer-matched", pm, "rq2_candidate_vs_controls.layer_matched_control_heldout_delta.empirical_p_candidate_beats_layer_matched")
    c6(f"S6.{tag}.arith_acc", f"{tag}: arithmetic accuracy (original format)", pm, "baselines.arithmetic_control.accuracy_mean")
    c6(f"S6.{tag}.copy_acc", f"{tag}: copying accuracy", pm, "baselines.induction_full.accuracy_mean")
    c6(f"S6.{tag}.arith_S", f"{tag}: arithmetic specificity (original format)", pm, "rq2_candidate_vs_controls.specificity.candidate")
    c6(f"S6.{tag}.arith_S_p", f"{tag}: arithmetic specificity p", pm, "rq2_candidate_vs_controls.specificity.empirical_p_candidate_beats_random")
    c6(f"S6.{tag}.mean_overlap", f"{tag}: mean top-5 overlap with zero top-5", pm, "mean_ablation.mean_vs_zero.top5_overlap_with_zero_candidates")
    c6(f"S6.{tag}.mean_sel_heldout", f"{tag}: mean-selected top-5 held-out delta (mean)", pm, "mean_ablation.rq2_candidate_vs_controls.candidate_heldout_delta_mean")
    c6(f"S6.{tag}.mean_sel_p", f"{tag}: mean-selected p vs random", pm, "mean_ablation.rq2_candidate_vs_controls.random_control_heldout_delta.empirical_p_candidate_beats_random")
    c6(f"S6.{tag}.mean_rand_p95", f"{tag}: random sets under mean, held-out p95", pm, "mean_ablation.rq2_candidate_vs_controls.random_control_heldout_delta.p95")
    c6(f"S6.{tag}.zero_heads_mean", f"{tag}: zero-selected heads under mean (post hoc)", NEU / "mean_vs_zero_posthoc.json", (key, "heldout_delta_under_mean_mean_over_candidates"))
    bf = NEU / "binomial_floor_intervals.json"
    c6(f"S6.{tag}.arith_k", f"{tag}: arithmetic correct count", bf, (key, "k_correct"))
    c6(f"S6.{tag}.arith_cp_hi", f"{tag}: arithmetic Clopper-Pearson upper", bf, (key, "clopper_pearson_ci95", "1"))
for key, tag in (("gpt2", "gpt2"), ("distilgpt2", "distil")):
    pr = NEU / f"{key}_camera_ready_robustness.json"
    c6(f"S6.{tag}.c1_same5", f"{tag}: C1 partitions with identical top 5", pr, "c1_partition_sensitivity.overlap_with_primary_counts.5")
    c6(f"S6.{tag}.c1_rand", f"{tag}: C1 partitions p<=.05 vs random", pr, ("c1_partition_sensitivity", "n_partitions_p_random_le_0.05"))
    c6(f"S6.{tag}.c1_lm", f"{tag}: C1 partitions p<=.05 vs layer-matched", pr, ("c1_partition_sensitivity", "n_partitions_p_layer_matched_le_0.05"))
    c6(f"S6.{tag}.c1_spec", f"{tag}: C1 partitions arithmetic specificity p<=.05", pr, ("c1_partition_sensitivity", "n_partitions_p_arith_specificity_le_0.05"))
    c6(f"S6.{tag}.c1_spec_pmed", f"{tag}: C1 median arithmetic specificity p", pr, "c1_partition_sensitivity.p_arith_specificity.median")
    c6(f"S6.{tag}.c2_n", f"{tag}: sequence control n", pr, "c2_sequence_control.baseline.n")
    c6(f"S6.{tag}.c2_acc", f"{tag}: sequence control accuracy", pr, "c2_sequence_control.baseline.accuracy_mean")
    c6(f"S6.{tag}.c2_S", f"{tag}: format-matched specificity", pr, "c2_sequence_control.primary_zero_candidates.candidate_specificity")
    c6(f"S6.{tag}.c2_p", f"{tag}: format-matched specificity p", pr, "c2_sequence_control.primary_zero_candidates.empirical_p_candidate_beats_random")
    c6(f"S6.{tag}.c2_ctrl", f"{tag}: top-5 delta on sequence control", pr, "c2_sequence_control.primary_zero_candidates.candidate_control_task_delta")
    c6(f"S6.{tag}.c2_ctrl_p95", f"{tag}: random sets on sequence control, p95", pr, "c2_sequence_control.primary_zero_candidates.random_control_task_delta_p95")
    c6(f"S6.{tag}.c2_ctrl_p", f"{tag}: p top-5 control delta >= random", pr, "c2_sequence_control.primary_zero_candidates.empirical_p_candidate_control_delta_ge_random")
    pv = REV / f"{key}_variable_length_copying.json"
    for L in ("3", "4", "5", "6"):
        c6(f"S6.{tag}.vl.L{L}", f"{tag}: VL copying delta at L={L}", pv, f"A_primary_transfer.per_length.{L}.candidate_delta")
        c6(f"S6.{tag}.vl.L{L}.p", f"{tag}: VL Holm p at L={L}", pv, f"A_primary_transfer.per_length.{L}.p_random_holm")
    rs = NEU / f"{key}_resample_copying.json"
    c6(f"S6.{tag}.rs", f"{tag}: zero-selected heads under resample", rs, "primary.r1_zero_selected_under_resample.heldout_delta_mean")
    c6(f"S6.{tag}.rs_p", f"{tag}: resample p vs random", rs, "primary.r1_zero_selected_under_resample.random_control.empirical_p")
    c6(f"S6.{tag}.rs_lo", f"{tag}: resample over source seeds, min", rs, "r4_source_sensitivity.r1_heldout_delta_range.0")
    c6(f"S6.{tag}.rs_hi", f"{tag}: resample over source seeds, max", rs, "r4_source_sensitivity.r1_heldout_delta_range.1")
c6("S6.gpt2.c2_numerals", "sequence control: numeral prompts", NEU / "gpt2_camera_ready_robustness.json", "c2_sequence_control.baseline.family_counts.numerals")
pj3 = REV / "gpt2_position_mean_ablation.json"
c6("S6.gpt2.pm", "GPT-2 zero-selected under position mean", pj3, "r1_zero_selected_under_position_mean.heldout_delta")
c6("S6.gpt2.pm_p", "GPT-2 position-mean p vs random", pj3, "r1_zero_selected_under_position_mean.p_random")
c6("S6.gpt2.pm_rand_p95", "GPT-2 position-mean random p95", pj3, "r1_zero_selected_under_position_mean.random_p95")
c6("S6.gpt2.pm_ov_zero", "position-mean top5 overlap with zero top5", pj3, "r3_agreement.overlap_top5.zero_selected_saved")
c6("S6.gpt2.pm_ov_rs", "position-mean top5 overlap with resample top5", pj3, "r3_agreement.overlap_top5.resample_selected")
pq = NEU / "qwen2.5-1.5b-instruct_arith_corrected_format.json"
c6("S6.qwen.arithfix_acc", "Qwen arithmetic accuracy, corrected format", pq, "corrected_arithmetic_baseline.accuracy_mean")
c6("S6.qwen.arithfix_S", "Qwen corrected-format specificity (zero)", pq, "specificity.zero.candidate_specificity")
c6("S6.qwen.arithfix_p", "Qwen corrected-format specificity p (zero)", pq, "specificity.zero.empirical_p_candidate_beats_random")
c6("S6.qwen.arithfix_orig", "Qwen original-format specificity (zero)", pq, "specificity.zero.original_format_specificity")
TASK1 = REV / "qwen2.5-1.5b-instruct_sequence_control_task1.json"
if TASK1.exists():
    metadata = json.loads(TASK1.read_text())["config"]
    if metadata["smoke"] or metadata["heads_swept"] != 336 or metadata["n_sequence_control"] != 92:
        raise ValueError("Incomplete Qwen control")
    for field in ("accuracy_mean", "n", "logprob_mean"):
        c6("S6.qwen.task1." + field, "Qwen sequence baseline " + field, TASK1, "sequence_control_baseline." + field)
    for mode in ("zero", "mean"):
        for field in ("candidate_specificity", "empirical_p_candidate_beats_random", "candidate_control_task_delta"):
            c6(f"S6.qwen.task1.{mode}.{field}", f"Qwen sequence {mode} {field}", TASK1,
               f"{mode}_candidates_{mode}_ablation.{field}")
    task_s = S6["S6.qwen.task1.zero.candidate_specificity"]
    task_p = S6["S6.qwen.task1.zero.empirical_p_candidate_beats_random"]


# Original GPT-2 and DistilGPT2 source b9eba2359d29e13c05a2ec7392251755c3a2f644.
# All three batteries are bundled. No collaborator ref is needed.
from battery_check import validate
BAT = {}
def battery(model):
    rel = f"revision/experiment_results/silent_failure_battery_{model}.json"
    path = ROOT / rel

    record = json.loads(path.read_text())
    if record.get("stopped") or not record["sanity_check"]["passed"]:
        raise ValueError(f"Battery incomplete or failed sanity check: {rel}")
    validate(model, record)
    return record, rel

def bclaim(cid, desc, model, keys):
    j, src = BAT[model]
    v = j
    for k in keys:
        v = v[k]
    ROWS.append({"id": cid, "claim": desc, "value": f"{v:.4f}" if isinstance(v, float) else str(v), "raw": v,
                 "source": src, "json_path": "/".join(map(str, keys))})
    return v
for model, tag in (("gpt2", "gpt2"), ("distilgpt2", "distil"), ("qwen2.5-1.5b-instruct", "qwen")):
    j, src = battery(model)
    if j is None:
        continue
    BAT[tag] = (j, src)
    bclaim(f"N2.{tag}.sanity", f"{tag}: battery sanity check passed", tag, ("sanity_check", "passed"))
    for impl in j["table"]:
        bclaim(f"N2.{tag}.cell.{impl}", f"{tag}: battery cell {impl}", tag, ("table", impl))
    for impl in ("a", "e_hook_attn_out"):
        if "summary" in j["implementations"].get(impl, {}):
            for t in ("T1", "T2", "T3", "T4"):
                bclaim(f"N2.{tag}.{impl}.nfail.{t}", f"{tag}: {impl} heads failing {t}", tag,
                       ("implementations", impl, "summary", "n_failing", t))
            bclaim(f"N2.{tag}.{impl}.n", f"{tag}: {impl} heads tested", tag, ("implementations", impl, "summary", "n_layer_head"))
            bclaim(f"N2.{tag}.{impl}.t4min", f"{tag}: {impl} min |d o| / |e|", tag,
                   ("implementations", impl, "summary", "worst", "T4_min_ratio"))
            plh = j["implementations"][impl]["per_layer_head"]
            bad = sorted(k for k, r in plh.items() if r.get("T4") is False)
            ROWS.append({"id": f"N2.{tag}.{impl}.t4heads", "claim": f"{tag}: {impl} heads failing T4",
                         "value": ";".join(bad), "raw": ";".join(bad), "source": src,
                         "json_path": f"computed: implementations/{impl}/per_layer_head/*/T4 is False"})
    if "c_sdpa" in j["implementations"]:
        for backend in ("c_sdpa", "c_eager"):
            for label in j["implementations"][backend].get("class_counts", {}):
                key = {"ignored with a warning": "ignored"}.get(label, label.replace(" ", "_"))
                bclaim(f"N2.{tag}.{backend}.{key}", f"{tag}: head_mask {backend} heads {label}", tag,
                       ("implementations", backend, "class_counts", label))
    for impl in ("b", "b-mean", "b-resample_seed2", "e_hook_z", "a", "c_sdpa"):
        if "summary" in j["implementations"].get(impl, {}):
            bclaim(f"N2.{tag}.{impl}.secs", f"{tag}: {impl} wall-clock seconds", tag, ("implementations", impl, "wall_clock_seconds"))
    bclaim(f"N2.{tag}.b.t3", f"{tag}: b worst T3 residual (rel)", tag, ("implementations", "b", "summary", "worst", "T3_rel"))
    if tag == "qwen":
        for impl in ("d_k", "d_v"):
            for key in ("median_heads_z_changed", "n_layer_head"):
                bclaim(f"N2.{tag}.{impl}.{key}", f"Qwen {impl} {key}", tag,
                       ("implementations", impl, "summary", key))
        bclaim("N2.qwen.P3", "Qwen grouped-query prediction held", tag, ("predictions", "P3", "held"))
    for pk in ("P1", "P2", "P4", "P5", "P6"):
        bclaim(f"N2.{tag}.{pk}", f"{tag}: prediction {pk} held", tag, ("predictions", pk, "held"))

# ---- outputs -------------------------------------------------------------------
(HERE / "tables").mkdir(exist_ok=True)
strata = []
for model, label in (("gpt2","GPT-2"),("distilgpt2","DistilGPT2")):
    for group in ("numerals","other"):
        cells = [label + ", " + group]
        for metric in ("drop","contrast"):
            vals = [claim(f"strata.{model}.{group}.{metric}.{j}", f"{label} {group} {metric} {part}",
                          REV / "sequence_strata.json", (model,"estimates",group,metric,str(j)))
                    for j,part in enumerate(("mean","lower","upper"))]
            cells.append("$%.3f$ $[%.3f,%.3f]$" % tuple(vals))
        strata.append(" & ".join(cells) + chr(92)*2)
(HERE / "tables/strata.tex").write_text(chr(10).join(strata)+chr(10))

with open(HERE / "claim_map.csv", "w", newline="") as f:
    w = csv.DictWriter(f, lineterminator="\n", fieldnames=["id", "claim", "value", "raw", "source", "json_path"])
    w.writeheader()
    w.writerows(ROWS)

lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Model & Own & Others & Bias & $W_O$ block & Own $>\tfrac12$ \\", r"\midrule"]
for name, s, o, b, w_, h, n_maj, n in dec_rows:
    lines.append(f"{name} & {s:.3f} & {o:.3f} & {('--' if name.startswith('Qwen') else f'{b:.3f}')} & {w_:.3f} & {n_maj}/{n} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "decomposition.tex").write_text("\n".join(lines) + "\n")

if ioi_rows:
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Hook & AUC & Within layer & P@26 & Core 9 \\", r"\midrule"]
    for m, a, lo, hi, wl, wlo, whi, pk, c9 in ioi_rows:
        lines.append(f"{dict(naive='Post-proj.', zero='Zero', mean='Mean', resample='Resample')[m]} & {a:.2f} [{lo:.2f}, {hi:.2f}] & {wl:.2f} [{wlo:.2f}, {whi:.2f}] & {pk:.2f} & {c9:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tables" / "ioi_recovery.tex").write_text("\n".join(lines) + "\n")

val = {r["id"]: r["raw"] for r in ROWS}
lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Model & Pearson $r$ & Top-5 & SD naive & SD correct \\", r"\midrule"]
for key, name, rk in (("gpt2", "GPT-2", "gpt2"), ("distilgpt2", "DistilGPT2", "distilgpt2"),
                      ("qwen", "Qwen2.5-1.5B", "qwen")):
    lines.append(f"{name} & {val[f'R0.{rk}.r']:.3f} & {val[f'R0.{rk}.top5']}/5 & "
                 f"{val[f'R4.{key}.naive.sd']:.3f} & {val[f'R4.{key}.correct.sd']:.3f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "naive_vs_correct.tex").write_text("\n".join(lines) + "\n")

def f2(x): return f"{x:.2f}"
def fp(x): return "0.001" if x < 0.0015 else f"{x:.2f}"
g, d, q = (lambda t: (lambda k: S6[f"S6.{t}.{k}"]))("gpt2"), (lambda k: S6[f"S6.distil.{k}"]), (lambda k: S6[f"S6.qwen.{k}"])
def vl(t):
    v = [S6[f"S6.{t}.vl.L{L}"] for L in "3456"]
    return f"{min(v):.2f}--{max(v):.2f}"
rows = [
    ("Held-out, matched controls", "Is the effect unusual among heads?",
     f"yes: {f2(g('heldout'))} vs {f2(g('rand_p95'))}/{f2(g('lm_p95'))}",
     f"yes: {f2(d('heldout'))} vs {f2(d('rand_p95'))}/{f2(d('lm_p95'))}",
     f"yes: {f2(q('heldout'))} vs {f2(q('rand_p95'))}/{f2(q('lm_p95'))}"),
    ("20 new splits", "Does it depend on the split?",
     f"no: same top 5 in {g('c1_same5')}/20; controls passed in {min(g('c1_rand'), g('c1_lm'))}/20",
     f"no: same top 5 in {d('c1_same5')}/20; controls passed in {min(d('c1_rand'), d('c1_lm'))}/20", "not run"),
    ("Answer offset 3--6", "Is it a fixed-offset shortcut?",
     f"no: {vl('gpt2')} at every offset", f"no: {vl('distil')} at every offset", "not run"),
    ("Format-matched control", "Is it specific to copying?",
     rf"\textbf{{no}}: $S={g('c2_S'):.2f}$, $p={fp(g('c2_p'))}$",
     rf"yes: $S={d('c2_S'):.2f}$, $p={fp(d('c2_p'))}$",
     "pending" if not TASK1.exists() else rf"$S={task_s:.2f}$, $p={task_p:.3f}$"),
    ("Replacement value", "Does the effect survive mean and resample?",
     rf"\textbf{{no}}: {g('zero_heads_mean'):.3f} and {g('rs'):.3f}",
     rf"partly: {d('zero_heads_mean'):.3f} and {d('rs'):.3f}",
     f"yes: {q('mean_sel_heldout'):.3f} (mean)"),
]
lines = [r"\begin{tabular}{@{}" + "".join(r">{\raggedright\arraybackslash}p{%s}" % w for w in ("2.4cm", "2.9cm", "3.4cm", "3.4cm", "2.6cm")) + "@{}}", r"\toprule",
         r"Check & Question & GPT-2 & DistilGPT2 & Qwen2.5-1.5B \\", r"\midrule"]
for r_ in rows:
    lines.append(" & ".join(r_) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(HERE / "tables" / "checks.tex").write_text("\n".join(lines) + "\n")

if BAT:
    def cell(tag, impl):
        if tag not in BAT:
            return "pending"
        if tag == "qwen" and impl == "d":
            table = BAT[tag][0]["table"]
            return rf"K:~{table['d_k']}, V:~{table['d_v']}"
        v = BAT[tag][0]["table"].get(impl)
        if v == "not run":
            return v
        if tag == "qwen" and impl in ("a", "e_hook_attn_out"):
            counts = BAT[tag][0]["implementations"][impl]["summary"]["n_failing"]
            return ", ".join(f"{k}: {n}" for k, n in counts.items() if n) or v
        if v is None:
            return "pending"
        if impl in ("a", "e_hook_attn_out"):
            bad = [r["id"] for r in ROWS if r["id"] == f"N2.{tag}.{impl}.t4heads"][0]
            heads = [r["raw"] for r in ROWS if r["id"] == f"N2.{tag}.{impl}.t4heads"][0]
            n = BAT[tag][0]["implementations"][impl]["summary"]["n_layer_head"]
            nf = BAT[tag][0]["implementations"][impl]["summary"]["n_failing"]
            return (rf"\textbf{{fail}}: T2, T3 ({nf['T2']}/{n}); T4 ({heads.replace('_', '.')})" if heads
                    else rf"\textbf{{fail}}: T2, T3 ({nf['T2']}/{n})")
        if v == "ignored with a warning":
            return r"\textbf{ignored} (warning)"
        if v == "ignored silently":
            return r"\textbf{ignored} (silent)"
        if v == "n/a":
            return "n/a (no KV groups)"
        return v
    def resample(tag):
        if tag not in BAT:
            return "pending"
        vals = {BAT[tag][0]["table"].get(f"b-resample_seed{k}") for k in (2, 3, 4)}
        return "pass" if vals == {"pass"} else "/".join(sorted(map(str, vals)))
    R = [("Pre-projection, zero (ours)", "b"), ("Pre-projection, mean", "b-mean"), ("Pre-projection, resample (3 seeds)", None),
         (r"TransformerLens \texttt{hook\_z}", "e_hook_z"), (r"\texttt{head\_mask}, eager attention", "c_eager"),
         (r"\texttt{head\_mask}, SDPA (default)", "c_sdpa"), ("Post-projection slice", "a"),
         (r"TransformerLens \texttt{hook\_attn\_out} slice", "e_hook_attn_out"), ("Key/value slice of the head's group", "d")]
    lines = [r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}p{1.58cm}>{\raggedright\arraybackslash}p{1.58cm}>{\raggedright\arraybackslash}p{1.44cm}@{}}",
             r"\toprule", r"Implementation & GPT-2 & DistilGPT2 & Qwen2.5 \\", r"\midrule"]
    for label, impl in R:
        cells = [resample(t) if impl is None else cell(t, impl) for t in ("gpt2", "distil", "qwen")]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tables" / "battery.tex").write_text("\n".join(lines) + "\n")

print(f"{len(ROWS)} claims -> claim_map.csv; tables: {sorted(p.name for p in (HERE / 'tables').iterdir())}")
