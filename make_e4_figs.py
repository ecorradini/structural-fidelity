"""make_e4_figs.py -- figures for E4 from results/gabm/*.json,*.csv.

Outputs (vector PDF):
  figures/gabm_profiles.pdf    -- per-cell SFP component profile (S1,S2,S3) heatmap/bars
  figures/gabm_sandwich.pdf    -- sandwich: null < classical < sim < real-vs-real per component
  figures/gabm_discordance.pdf -- baseline vs SFP cell-ordering scatter + Kendall tau
  figures/model_size.pdf       -- SFP components vs model scale
"""
import os
import json
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "gabm")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)


def load_json(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def load_profiles():
    rows = []
    with open(os.path.join(RES, "profiles.csv")) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def fnum(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
def fig_profiles():
    rows = load_profiles()
    # aggregate per cell (mean over seeds)
    cells = {}
    for r in rows:
        cells.setdefault(r["cell"], {"S1": [], "S2": [], "S3": []})
        for k in ("S1", "S2", "S3"):
            cells[r["cell"]][k].append(fnum(r[k]))
    order = ["none/off", "none/on", "demographic/off", "demographic/on",
             "rich/off", "rich/on"]
    order = [c for c in order if c in cells]
    comps = ["S1", "S2", "S3"]
    mat = np.array([[np.nanmean(cells[c][k]) for k in comps] for c in order])

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ci, k in enumerate(comps):
        ax = axes[ci]
        vals = mat[:, ci]
        ax.barh(range(len(order)), vals, color="#3b6ea5")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order if ci == 0 else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{k}", fontsize=11)
        ax.set_xlabel("standardized divergence" if k != "S3" else "S3 (overlap err)",
                      fontsize=8)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("E4 GABM SFP component profiles vs CS-Aarhus (mean over 3 seeds)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "gabm_profiles.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_sandwich():
    sw = load_json("sandwich.json")["anchors"]
    rows = load_profiles()
    sim = {"S1": [], "S2": [], "S3": []}
    for r in rows:
        for k in sim:
            sim[k].append(fnum(r[k]))
    sim_mean = {k: np.nanmean(v) for k, v in sim.items()}

    comps = ["S1", "S2", "S3"]
    anchors = ["null_floor", "classical", "SIM", "real_vs_real"]
    colors = {"null_floor": "#999999", "classical": "#e08a3c",
              "SIM": "#c0392b", "real_vs_real": "#2e7d32"}
    labels = {"null_floor": "null floor", "classical": "classical",
              "SIM": "GABM (this sim)", "real_vs_real": "real-vs-real"}

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ci, k in enumerate(comps):
        ax = axes[ci]
        vals = []
        for a in anchors:
            if a == "SIM":
                vals.append(sim_mean[k])
            else:
                vals.append(sw[a][k])
        xs = range(len(anchors))
        ax.bar(xs, vals, color=[colors[a] for a in anchors])
        ax.set_xticks(list(xs))
        ax.set_xticklabels([labels[a] for a in anchors], rotation=35,
                           ha="right", fontsize=7)
        ax.set_title(k, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("E4 sandwich: null < classical < GABM < real-vs-real (per SFP component)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "gabm_sandwich.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_discordance():
    disc = load_json("discordance.json")
    agg = disc["per_cell_aggregate"]
    sfp = np.array([a["SFP"] for a in agg])
    idgg = np.array([a["idgg"] for a in agg])
    ctrl = np.array([a["control_mmd"] for a in agg])
    degm = np.array([a["degree_mmd"] for a in agg])
    kt = disc["kendall_tau"]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panels = [("idgg", idgg, "IDGG score", kt["idgg_vs_sfp"]["tau"]),
              ("degree_mmd", degm, "degree-MMD", kt["degree_mmd_vs_sfp"]["tau"]),
              ("control_mmd", ctrl, "control-MMD", kt["control_mmd_vs_sfp"]["tau"])]
    for ax, (name, y, lab, tau) in zip(axes, panels):
        ax.scatter(sfp, y, color="#3b6ea5", s=40)
        # rank annotation
        for i, a in enumerate(agg):
            ax.annotate(a["cell"], (sfp[i], y[i]), fontsize=6, alpha=0.7,
                        xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("SFP score (lower=better)", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_title(f"{lab}\nKendall tau={tau:.2f}", fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle("E4 discordance: baseline cell-ordering vs SFP cell-ordering",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(FIG, "gabm_discordance.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_model_size():
    ms = load_json("model_size.json")
    models = ms.get("models", {})
    order = [m for m in ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"] if m in models]
    comps = ["mean_S1", "mean_S2", "mean_S3"]
    labels = {"mean_S1": "S1", "mean_S2": "S2", "mean_S3": "S3"}

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(order))
    w = 0.25
    for i, comp in enumerate(comps):
        vals = [models[m][comp] for m in order]
        ax.bar(x + (i - 1) * w, vals, w, label=labels[comp])
    ax.set_xticks(x)
    ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel("standardized divergence (lower=better)", fontsize=9)
    ax.set_title("E4 model-size ablation (cell=demographic/off, n=%d, %d rounds)"
                 % (ms["config"]["n"], ms["config"]["rounds"]), fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "model_size.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    fig_profiles()
    fig_sandwich()
    fig_discordance()
    fig_model_size()
    print("figures written to", FIG)
