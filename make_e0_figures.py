"""Generate E0 calibration figures from results/calibration/*.json.

Outputs (vector PDF, Agg backend):
  figures/calibration_falsefail.pdf -- per-component measured false-FAIL rate
      per dataset, with the target band [0.02, 0.08] shaded and the nominal
      0.05 line.
  figures/sandwich.pdf -- per-component sandwich: null center (0), classical
      D_phi, and real-vs-real floor (median + IQR), per dataset.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(HERE, "results", "calibration")
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# also drop copies next to the paper
PAPER_FIG = os.path.normpath(os.path.join(HERE, "..", "paper", "figures"))


def load(name):
    with open(os.path.join(CAL, name)) as fh:
        return json.load(fh)


COMPS = ["S1", "S2", "S3", "S4", "S5"]


def fig_falsefail(false_fail):
    datasets = list(false_fail.keys())
    x = np.arange(len(COMPS))
    width = 0.8 / max(len(datasets), 1)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.axhspan(0.02, 0.08, color="green", alpha=0.12, label="target band [0.02, 0.08]")
    ax.axhline(0.05, color="green", lw=1.0, ls="--", alpha=0.7, label="nominal 0.05")
    colors = plt.cm.tab10(np.linspace(0, 1, len(datasets)))
    for di, dname in enumerate(datasets):
        comps = false_fail[dname]["components"]
        vals = [comps.get(c, {}).get("false_fail_rate", np.nan) for c in COMPS]
        ax.bar(x + di * width - 0.4 + width / 2, vals, width,
               label=dname, color=colors[di], edgecolor="black", lw=0.5)
        for xi, v in zip(x + di * width - 0.4 + width / 2, vals):
            if np.isfinite(v):
                ax.text(xi, v + 0.002, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(COMPS)
    ax.set_ylabel("measured false-FAIL rate (held-out)")
    ax.set_xlabel("SFP component")
    ax.set_title("E0: per-component null calibration false-FAIL rate (seed 42)")
    ax.set_ylim(0, max(0.12, ax.get_ylim()[1]))
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    for d in (FIGDIR, PAPER_FIG):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, "calibration_falsefail.pdf"))
    plt.close(fig)
    print("  wrote calibration_falsefail.pdf")


def fig_sandwich(sandwich):
    datasets = list(sandwich.keys())
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
    for ai, dname in enumerate(datasets):
        ax = axes[0][ai]
        sw = sandwich[dname]
        comps = [c for c in COMPS if c in sw]
        x = np.arange(len(comps))
        null_center = np.zeros(len(comps))
        classical = [sw[c]["classical_D_phi"] for c in comps]
        rvr_med = [sw[c]["real_vs_real_median"] for c in comps]
        rvr_q95 = [sw[c]["real_vs_real_q95"] for c in comps]
        # rungs
        ax.scatter(x, null_center, marker="_", s=400, color="gray",
                   label="null center (0)", zorder=3)
        ax.scatter(x, classical, marker="o", s=70, color="tab:orange",
                   label="classical D_phi", zorder=4)
        ax.scatter(x, rvr_med, marker="D", s=60, color="tab:blue",
                   label="real-vs-real median", zorder=4)
        # real-vs-real spread bar (median..q95)
        for xi, m, q in zip(x, rvr_med, rvr_q95):
            if np.isfinite(m) and np.isfinite(q):
                ax.plot([xi, xi], [m, q], color="tab:blue", lw=2, alpha=0.4, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(comps)
        ax.set_ylabel("standardized divergence D_phi")
        ax.set_title(f"sandwich -- {dname}")
        ax.axhline(0, color="black", lw=0.6, alpha=0.4)
        ax.legend(fontsize=7.5, loc="upper left")
        ax.set_yscale("symlog", linthresh=1.0)
    fig.suptitle("E0 sandwich: null floor < classical < real-vs-real (per component)",
                 y=1.02, fontsize=11)
    fig.tight_layout()
    for d in (FIGDIR, PAPER_FIG):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, "sandwich.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote sandwich.pdf")


def main():
    false_fail = load("false_fail.json")
    sandwich = load("sandwich.json")
    print("Generating E0 figures ...")
    fig_falsefail(false_fail)
    fig_sandwich(sandwich)
    print("Done.")


if __name__ == "__main__":
    main()
