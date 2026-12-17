#!/usr/bin/env python3
"""make_figures_v2.py -- camera-ready figures for the DMKD submission (2026-09-22).
Springer style: no titles inside figures, sans-serif lettering 8-10 pt, width
119 mm (single-column small-format journal), patterns/markers besides colours.
Panels are labelled (a), (b) ... ; captions live in the LaTeX source.
Outputs PDF into paper/figures/ (vector, fonts embedded)."""
import os, sys, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results"); OUT = os.path.join(HERE, "..", "paper", "figures"); os.makedirs(OUT, exist_ok=True)
E3DIR = "gabm_lazega_outdeg"   # E3 harness reported in the paper (budgets proportional to the real out-degrees)
rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                 "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                 "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                 "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4})
MM = 1 / 25.4; W1 = 119 * MM; W2 = 174 * MM
COMP = ["S1", "S2", "S3", "S4", "S5"]
CLR = {"S1": "#1b9e77", "S2": "#d95f02", "S3": "#7570b3", "S4": "#e7298a", "S5": "#66a61e", "grey": "#666666", "blk": "#000000"}
MK = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]; LS = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight"); plt.close(fig); print("wrote", name)


def label(ax, txt):
    ax.text(-0.12, 1.04, txt, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- E0 calibration
def fig_calibration():
    ff = json.load(open(os.path.join(RES, "calibration_v2", "false_fail.json")))
    cells = [("S1", "$S_1$ ($r_{\\deg}$)"), ("S1_r_a", "$S_1$ ($r_a$)"), ("S2", "$S_2$"), ("S3", "$S_3$"), ("S4", "$S_4$"),
             ("S5", "$S_5$ ($\\lambda_2$)"), ("S5_R", "$S_5$ ($R$)")]
    fig, ax = plt.subplots(figsize=(W1, 55 * MM))
    x = np.arange(len(cells)); w = 0.36
    for k, (ds, lab, hatch) in enumerate([("aarhus", "CS-Aarhus", ""), ("lazega", "Lazega", "//")]):
        vals = [ff[ds]["components"].get(c, {}).get("false_fail_rate", np.nan) for c, _ in cells]
        ax.bar(x + (k - 0.5) * w, vals, w, label=lab, color=["#4575b4", "#d73027"][k], hatch=hatch, edgecolor="black", linewidth=0.5)
    ax.axhspan(0.02, 0.08, color="grey", alpha=0.18, lw=0); ax.axhline(0.05, color="grey", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in cells]); ax.set_ylabel("null-exceedance rate"); ax.set_ylim(0, 0.11)
    ax.legend(frameon=False, ncol=2, loc="upper left"); save(fig, "calibration_falsefail.pdf")


# ---------------------------------------------------------------- E0 sandwich (Lazega target)
def fig_sandwich(resdir=E3DIR):
    S = json.load(open(os.path.join(RES, resdir, "sandwich.json")))
    fig, axes = plt.subplots(1, 5, figsize=(W2, 48 * MM))
    for ax, c in zip(axes, COMP):
        raw = np.array(S["floor"][c]["raw"]); raw = raw[np.isfinite(raw)]
        ax.boxplot(raw, positions=[2], widths=0.5, showfliers=False, medianprops={"color": CLR[c]})
        ax.scatter([0], [S["null_floor"][c]], marker="s", color="black", zorder=3)
        ax.scatter([1], [S["classical"][c]], marker="^", color="black", zorder=3)
        try:
            rn = json.load(open(os.path.join(RES, resdir, "controls.json")))["random_nominator"]["by_cell"]["demographic/off"][c]   # recommender off, as in the sandwich table
            ax.scatter([3], [rn], marker="D", color="#d62728", zorder=3)
            hm = json.load(open(os.path.join(RES, resdir, "controls_homophily.json")))["by_cell"]["demographic/off"][c]["mean"]
            ax.scatter([4], [hm], marker="v", color="#2ca02c", zorder=3)
            ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["null", "DCSBM", "real-vs-real", "random nom.", "attr.-sim. nom."], rotation=35, ha="right"); ax.set_xlim(-0.6, 4.6)
        except Exception:
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["null", "DCSBM", "real-vs-real"], rotation=35, ha="right"); ax.set_xlim(-0.6, 2.6)
        ax.set_title(f"${c[0]}_{c[1]}$", fontsize=8)
    axes[0].set_ylabel("component value"); save(fig, "sandwich.pdf")


# ---------------------------------------------------------------- E2 / E2b sweeps
def fig_sweep(csvname, outname):
    rows = list(csv.DictReader(open(os.path.join(RES, "sensitivity_full", csvname))))
    rows.sort(key=lambda r: float(r["r_deg"])); r = np.array([float(x["r_deg"]) for x in rows])
    fig, (a, b) = plt.subplots(2, 1, figsize=(W1, 105 * MM), sharex=True)
    for i, (k, lab) in enumerate([("D_r_deg", "$S_1$: $D_{r_{\\deg}}$"), ("D_lambda2", "$S_5$: $D_{\\lambda_2}$"), ("D_R_targ", "$S_5$: $D_R$"), ("D_pc", "$D_{p_c}$ (constant 0)")]):
        a.plot(r, [float(x[k]) for x in rows], marker=MK[i], ls=LS[i], label=lab)
    a.set_ylabel("divergence (null-SD units)"); a.legend(frameon=False, ncol=2); label(a, "(a)")
    for i, (k, lab) in enumerate([("degree_mmd", "degree-MMD$^2$"), ("idgg_degree", "IDGG degree term"), ("idgg", "IDGG full"), ("clustering_mmd", "clustering-MMD$^2$"),
                                  ("netlsd", "NetLSD"), ("portrait", "Portrait div."), ("dmeasure", "D-measure")]):
        v = np.array([float(x[k]) for x in rows]); rng_ = np.nanmax(v) - np.nanmin(v)
        y = (v - np.nanmin(v)) / rng_ if rng_ > 1e-9 else np.zeros_like(v)
        b.plot(r, y, marker=MK[i], ls=LS[i % len(LS)], label=lab + (" (flat)" if rng_ <= 1e-9 else ""))
    b.set_ylabel("baseline, rescaled to [0, 1]"); b.set_xlabel("degree assortativity $r_{\\deg}$ of the rewired graph"); label(b, "(b)")
    b.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.24), columnspacing=1.0, handletextpad=0.4)   # below the axes: inside it covered the curves
    save(fig, outname)


# ---------------------------------------------------------------- E6 scalability
def fig_scalability():
    rows = json.load(open(os.path.join(RES, "scalability", "timings.json")))
    n = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(W1, 60 * MM))
    for i, (k, lab) in enumerate([("t_r_deg", "$r_{\\deg}$"), ("t_beta", "$\\beta$"), ("t_lambda2", "$\\lambda_2$"), ("t_R_targ", "$R$ (targeted)"),
                                  ("t_louvain", "communities (Louvain)"), ("t_S2_profile", "$\\Pi$ (S$_2$ profile)"), ("t_config_null_draw", "one null draw")]):
        ax.loglog(n, [max(r[k], 1e-4) for r in rows], marker=MK[i], ls=LS[i % len(LS)], label=lab)
    ax.set_xlabel("number of nodes $n$ (mean degree 10)"); ax.set_ylabel("wall-clock seconds"); ax.legend(frameon=False, ncol=2, fontsize=6.5)
    save(fig, "scalability.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["calibration", "sandwich", "sweep", "scalability"]
    if "calibration" in which: fig_calibration()
    if "sandwich" in which: fig_sandwich()
    if "sweep" in which:
        fig_sweep("aarhus_lunch_sweep.csv", "sensitivity_sweep.pdf"); fig_sweep("asnr_macaque_grooming_sweep.csv", "sensitivity_noncanonical.pdf")
    if "scalability" in which and os.path.exists(os.path.join(RES, "scalability", "timings.json")): fig_scalability()


# ---------------------------------------------------------------- E3 three tiers
def fig_threetier():
    T = json.load(open(os.path.join(RES, "identifiability", "threetier.json")))
    tiers = T["auc_by_tier"]; order = ["tier0_single_layer", "tier1_cross_layer_unaligned", "tier2_aligned"]
    nice = {"tier0_single_layer": "single-layer", "tier1_cross_layer_unaligned": "cross-layer, unaligned", "tier2_aligned": "aligned"}
    fig, ax = plt.subplots(figsize=(W1, 62 * MM)); x = 0; ticks = []; cols = ["#999999", "#fdae61", "#d7191c"]
    for t, col in zip(order, cols):
        items = sorted(tiers[t].items(), key=lambda kv: kv[1])
        for k, v in items:
            ax.bar(x, v, color=col, edgecolor="black", linewidth=0.4); ticks.append((x, k.replace("L1_", "layer 1: ").replace("L2_", "layer 2: ").replace("X_absdiff_", "|Δ| ").replace("X_ks_degrees", "KS(deg 1, deg 2)").replace("A_rho12_aligned", "ρ₁₂ (aligned)").replace("_", " "))); x += 1
        x += 0.8
    ax.axhline(0.5, color="black", lw=0.8, ls="--"); ax.set_ylim(0.4, 1.02); ax.set_ylabel("AUC, τ = 0 vs τ = 0.8")
    ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], rotation=60, ha="right", fontsize=6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=nice[t]) for t, c in zip(order, cols)], frameon=False, loc="upper left", fontsize=7)
    save(fig, "identifiability_threetier.pdf")


# ---------------------------------------------------------------- E4 profiles + model size
def _floor_band(ax, V, c, x0, x1, resdir=E3DIR):
    f = V["floor"][c]; ax.axhspan(f["q05"], f["q95"], color="#cccccc", alpha=0.5, lw=0); ax.axhline(f["median"], color="black", lw=0.8)
    ax.axhline(V["null_floor"][c], color="black", lw=0.8, ls=":"); ax.axhline(V["classical"][c], color="black", lw=0.8, ls="--")
    try:
        Cc = json.load(open(os.path.join(RES, resdir, "controls.json")))["random_nominator"]["by_cell"]["demographic/off"][c]   # recommender off
        ax.axhline(Cc, color="#d62728", lw=0.8, ls=(0, (1, 1)))
    except Exception:
        pass
    try:
        Hc = json.load(open(os.path.join(RES, resdir, "controls_homophily.json")))["by_cell"]["demographic/off"][c]["mean"]
        ax.axhline(Hc, color="#2ca02c", lw=0.8, ls=(0, (3, 1, 1, 1)))
    except Exception:
        pass


def fig_gabm_profiles(resdir=E3DIR):
    V = json.load(open(os.path.join(RES, resdir, "verdicts.json")))
    cells = list(V["cells"].keys()); order = [c for c in ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"] if c in cells]
    # small-format journal: 119 mm wide, lettering >= 7 pt at final size (2 x 3 grid, legend in the last cell)
    fig, grid = plt.subplots(2, 3, figsize=(W1, 112 * MM), gridspec_kw={"wspace": 0.38, "hspace": 0.62})
    axes = list(grid.flat[:5]); lax = grid.flat[5]; lax.axis("off")
    for ax, c in zip(axes, COMP):
        _floor_band(ax, V, c, -0.5, len(order) - 0.5, resdir)
        for i, cell in enumerate(order):
            vals = V["cells"][cell][c]["values"]; verdict = V["cells"][cell][c]["verdict"]
            mk = {"FAIL": "X", "PASS": "o", "INCONCLUSIVE": "s"}.get(verdict, "s")
            ax.scatter([i] * len(vals), vals, marker=mk, color=CLR[c], s=16, zorder=3)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([o.replace("demographic", "demo.") for o in order], fontsize=7, rotation=90)
        ax.set_xlim(-0.6, len(order) - 0.4); ax.set_title(f"${c[0]}_{c[1]}$", fontsize=8)
    axes[0].set_ylabel("component value (per seed)"); axes[3].set_ylabel("component value (per seed)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="black", lw=0.8, label="real-vs-real floor,\nmedian"), Line2D([], [], color="#cccccc", lw=6, alpha=0.5, label="floor, 90% band"),
                        Line2D([], [], color="black", lw=0.8, ls=":", label="null floor"), Line2D([], [], color="black", lw=0.8, ls="--", label="DCSBM reference"), Line2D([], [], color="#d62728", lw=0.8, ls=(0, (1, 1)), label="random nominator"), Line2D([], [], color="#2ca02c", lw=0.8, ls=(0, (3, 1, 1, 1)), label="attribute-similarity\nnominator (demographic)"),
                        Line2D([], [], marker="X", color="grey", ls="", label="FAIL"), Line2D([], [], marker="s", color="grey", ls="", label="inconclusive"), Line2D([], [], marker="o", color="grey", ls="", label="PASS")],
               frameon=False, fontsize=7, loc="center left", ncol=1, bbox_to_anchor=(lax.get_position().x0 - 0.05, lax.get_position().y0 + lax.get_position().height / 2),
               handlelength=2.2, labelspacing=0.55)
    save(fig, "gabm_profiles.pdf")


def fig_model_size(resdir=E3DIR):
    V = json.load(open(os.path.join(RES, resdir, "verdicts.json"))); ms = V.get("model_size", {})
    if not ms: print("no model-size data"); return
    order = [m for m in ["gpt-4.1-nano", "gpt-4o-mini", "gpt-4.1", "gpt-5"] if m in ms]
    fig, axes = plt.subplots(1, 5, figsize=(W2, 50 * MM))
    for ax, c in zip(axes, COMP):
        _floor_band(ax, V, c, -0.5, len(order) - 0.5, resdir)
        for i, m in enumerate(order):
            vals = ms[m][c]["values"]; mk = {"FAIL": "X", "PASS": "o", "INCONCLUSIVE": "s"}.get(ms[m][c].get("verdict", ""), "s")
            ax.scatter([i] * len(vals), vals, marker=mk, color=CLR[c], s=16, zorder=3)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right", fontsize=6); ax.set_title(f"${c[0]}_{c[1]}$", fontsize=8)
    axes[0].set_ylabel("component value (per seed)"); save(fig, "model_size.pdf")


if __name__ == "__main__" and any(a in sys.argv for a in ("threetier", "gabm", "modelsize", "dryrun-test")):
    if "threetier" in sys.argv: fig_threetier()
    if "gabm" in sys.argv: fig_gabm_profiles()
    if "modelsize" in sys.argv: fig_model_size()
    if "dryrun-test" in sys.argv: fig_gabm_profiles("gabm_lazega_dryrun"); fig_model_size("gabm_lazega_dryrun")


def fig_rmse():
    d = json.load(open(os.path.join(RES, "identifiability", "summary.json")))
    ns = sorted(int(k) for k in d["rmse_by_n"]); r = [d["rmse_by_n"][str(n)] for n in ns]
    fig, ax = plt.subplots(figsize=(W1 * 0.55, 50 * MM))
    ax.loglog(ns, r, marker="o", color="#d95f02", label="RMSE$(\\hat\\tau)$")
    c = r[0] * ns[0] ** 0.5; ax.loglog(ns, [c / n ** 0.5 for n in ns], ls="--", color="black", lw=0.8, label="$n^{-1/2}$ reference")
    ax.set_xlabel("$n$"); ax.set_ylabel("RMSE of $\\hat\\tau$"); ax.legend(frameon=False, fontsize=6.5); save(fig, "identifiability_rmse.pdf")


if __name__ == "__main__" and "rmse" in sys.argv:
    fig_rmse()
