#!/usr/bin/env python3
"""
Generates the charts for the NeurIPS 2026 workshop poster, reading only
from the saved result JSON in neurips/experiment_results/ -- no numbers
are re-derived or guessed here. Sized for print (inches = printed size).

  poster_rq1_metric.pdf     RQ1: accuracy and log-prob, copying vs. arithmetic
                            (separate panels, no dual axis; exact binomial
                            interval for the 0/200 arithmetic accuracy)
  poster_rq2_controls.pdf   RQ2: candidate vs. random / layer-matched controls
  poster_rq2_specificity.pdf RQ2: candidate specificity under three contrasts
  poster_rq3_baseline.pdf   RQ3: zero-selected GPT-2 heads under zero, mean,
                            and resample replacement

The RQ0 scatter is the paper's figures/rq0_naive_vs_correct.pdf, reused as is.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "neurips" / "experiment_results"
OUT = ROOT / "neurips" / "poster" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CAND = "#4C72B0"     # candidate heads (same blue as the paper's Figure 1)
CTRL = "#7F7F7F"     # controls / null (darkened from the paper's grey for print contrast)
LOGP = "#DD8452"     # log-prob (same orange as the paper's Figure 1)

BASE = {
    "font.size": 22, "axes.titlesize": 22, "axes.labelsize": 22,
    "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E5E5E5",
    "axes.axisbelow": True, "pdf.fonttype": 42,
}
plt.rcParams.update(BASE)


def load(name):
    with open(RES / name) as f:
        return json.load(f)


def err(center, lo, hi):
    return [[center - lo], [hi - center]]


def save(fig, stem):
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq1_metric(g, binom):
    b = g["baselines"]
    tasks = [("copying", b["induction_full"]), ("arithmetic", b["arithmetic_control"])]
    cp = binom["gpt2"]["clopper_pearson_ci95"]
    assert binom["gpt2"]["k_correct"] == 0 and binom["gpt2"]["n"] == 200

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.3, 3.4))
    x = np.arange(2)
    acc = [t["accuracy_mean"] for _, t in tasks]
    lo = [tasks[0][1]["accuracy_ci95"][0], cp[0]]
    hi = [tasks[0][1]["accuracy_ci95"][1], cp[1]]
    a1.bar(x, acc, 0.7, color=CAND)
    a1.errorbar(x, acc, yerr=[np.subtract(acc, lo), np.subtract(hi, acc)], fmt="none", ecolor="black", capsize=6, lw=2)
    a1.set_xticks(x, ["copy", "arith."])
    a1.set_ylim(0, 1.0)
    a1.set_ylabel("")
    a1.set_title("Accuracy", fontsize=20)
    a1.set_yticks([0, 0.5, 1.0], ["0", ".5", "1"])
    a1.text(0, acc[0] - 0.06, f"{acc[0]:.1%}", ha="center", va="top", color="white", fontweight="bold", fontsize=19, rotation=90)
    a1.text(1, 0.06, "0/200", ha="center", va="bottom", fontsize=20)

    lp = [t["logprob_mean"] for _, t in tasks]
    lpl = [t["logprob_ci95"][0] for _, t in tasks]
    lph = [t["logprob_ci95"][1] for _, t in tasks]
    a2.bar(x, lp, 0.55, color=LOGP)
    a2.errorbar(x, lp, yerr=[np.subtract(lp, lpl), np.subtract(lph, lp)], fmt="none", ecolor="black", capsize=6, lw=2)
    a2.set_xticks(x, ["copy", "arith."])
    a2.set_title("Log-prob", fontsize=20)
    a2.set_yticks([0, -4, -8])
    for i, v in enumerate(lp):
        a2.text(i, v - 0.25, f"{v:.2f}", ha="center", va="top", fontsize=20)
    a2.set_ylim(min(lpl) - 1.6, 0)
    a2.axhline(0, color="black", lw=1)
    save(fig, "poster_rq1_metric")


def rq2_controls(g):
    r = g["rq2_candidate_vs_controls"]
    rc, lc = r["random_control_heldout_delta"], r["layer_matched_control_heldout_delta"]
    labels = ["top-5\ncandidates", "random\nheads", "layer-\nmatched"]
    vals = [r["candidate_heldout_delta_mean"], rc["mean"], lc["mean"]]
    lo = [r["candidate_heldout_delta_ci95"][0], rc["p5"], lc["p5"]]
    hi = [r["candidate_heldout_delta_ci95"][1], rc["p95"], lc["p95"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(3)
    ax.bar(x, vals, 0.6, color=[CAND, CTRL, CTRL])
    ax.errorbar(x, vals, yerr=[np.subtract(vals, lo), np.subtract(hi, vals)], fmt="none", ecolor="black", capsize=6, lw=2)
    for i, v in enumerate(vals):
        ax.text(i, hi[i] + 0.012, f"{v:.3f}", va="bottom", ha="center", fontsize=18, fontweight="bold" if i == 0 else None)
    ax.set_xticks(x, labels)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("held-out Δ log-prob (nats)")
    ax.set_title(f"Beats both controls (p = {rc['empirical_p_candidate_beats_random']:.3f} each)")
    ax.set_ylim(-0.06, 0.53)
    save(fig, "poster_rq2_controls")


def rq2_specificity(g, n5, seq):
    rows = [
        ("arithmetic\nN = 200", g["rq2_candidate_vs_controls"]["specificity"], "candidate", "random_control_mean",
         "random_control_p5", "random_control_p95", "empirical_p_candidate_beats_random"),
        ("arithmetic\nN = 500", n5["rq2_candidate_vs_controls"]["specificity"], "candidate", "random_control_mean",
         "random_control_p5", "random_control_p95", "empirical_p_candidate_beats_random"),
        ("sequence\n(format-matched)", seq, "candidate_specificity", "random_specificity_mean",
         "random_specificity_p5", "random_specificity_p95", "empirical_p_candidate_beats_random"),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 3.55))
    xs = [0, 1, 2.3]
    for i, (lab, d, kc, km, k5, k95, kp) in zip(xs, rows):
        ax.plot([i, i], [d[k5], d[k95]], color=CTRL, lw=10, alpha=0.45, solid_capstyle="butt")
        ax.plot(i, d[km], marker="_", color=CTRL, ms=34, mew=4)
        ax.plot(i, d[kc], marker="o", color=CAND, ms=16, markeredgecolor="white", mew=2)
        ax.text(i + 0.22, d[kc], f"p = {d[kp]:.3f}", va="center", ha="left", fontsize=20)
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_xticks(xs, [r[0] for r in rows])
    ax.tick_params(axis="x", labelsize=20)
    ax.set_xlim(-0.4, 3.3)
    ax.set_ylabel("S (nats)")
    ax.text(-0.35, 0.265, "↑ S > 0: hurts copying more", fontsize=20, color="#333333", va="top")
    ax.set_ylim(-0.19, 0.28)
    ax.plot([], [], "o", color=CAND, ms=12, label="top-5 heads")
    ax.plot([], [], color=CTRL, lw=10, alpha=0.45, label="random sets,\n5th–95th pct.")
    ax.plot([], [], "_", color=CTRL, ms=20, mew=4, label="random mean")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, handlelength=1.2)
    save(fig, "poster_rq2_specificity")


def rq3_baseline(g, mean_rq2, posthoc, rs):
    z = g["rq2_candidate_vs_controls"]
    r1 = rs["primary"]["r1_zero_selected_under_resample"]
    assert posthoc["gpt2"]["zero_selected_candidates"] == ["0_0", "0_7", "1_3", "11_0", "0_10"]
    assert [list(h) for h in r1["heads"]] == [[0, 0], [0, 7], [1, 3], [11, 0], [0, 10]]
    cand = [z["candidate_heldout_delta_mean"], posthoc["gpt2"]["heldout_delta_under_mean_mean_over_candidates"],
            r1["heldout_delta_mean"]]
    cand_ci = [z["candidate_heldout_delta_ci95"], None, r1["heldout_delta_ci95"]]
    ctrl = [z["random_control_heldout_delta"], mean_rq2["random_control_heldout_delta"], r1["random_control"]]
    tags = ["primary", "post hoc", "pre-specified"]

    fig, ax = plt.subplots(figsize=(10.6, 3.05))
    x, w = np.arange(3), 0.36
    ax.bar(x - w / 2, cand, w, color=CAND, label="same 5 heads (picked under zero)")
    ax.bar(x + w / 2, [c["mean"] for c in ctrl], w, color=CTRL, label="random 5-head sets")
    for i in range(3):
        if cand_ci[i] is not None:
            ax.errorbar(x[i] - w / 2, cand[i], yerr=err(cand[i], *cand_ci[i]), fmt="none", ecolor="black", capsize=6, lw=2)
        ax.errorbar(x[i] + w / 2, ctrl[i]["mean"], yerr=err(ctrl[i]["mean"], ctrl[i]["p5"], ctrl[i]["p95"]),
                    fmt="none", ecolor="#444444", capsize=5, lw=1.5)
        ax.text(x[i] - w / 2, (cand_ci[i][1] if cand_ci[i] else cand[i]) + 0.012, f"{cand[i]:.3f}",
                ha="center", va="bottom", fontsize=20, fontweight="bold")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(x, [f"{n}\n({t})" for n, t in zip(["zero", "mean", "resample"], tags)])
    ax.set_ylabel("Δ (nats)")
    ax.set_ylim(-0.06, 0.55)
    ax.set_yticks([0, 0.2, 0.4])
    ax.legend(loc="upper right", frameon=False)
    save(fig, "poster_rq3_baseline")


if __name__ == "__main__":
    g = load("gpt2_results.json")
    rq1_metric(g, load("binomial_floor_intervals.json"))
    rq2_controls(g)
    rq2_specificity(g, load("gpt2_n500_results.json"),
                    load("gpt2_camera_ready_robustness.json")["c2_sequence_control"]["primary_zero_candidates"])
    rq3_baseline(g, load("gpt2_meanablation_results.json")["mean_ablation"]["rq2_candidate_vs_controls"],
                 load("mean_vs_zero_posthoc.json"), load("gpt2_resample_copying.json"))
    print("wrote", sorted(p.name for p in OUT.glob("poster_*.pdf")))
