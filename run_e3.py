"""run_e3.py -- Experiment E3: CMSBM identifiability (empirical confirmation of
Proposition 4). No LLM. THE CENTERPIECE.

Corrected design (matches the repaired Prop. 4):
  * For ANY connectivity matrix B, each layer of CMSBM(n,B,tau) is marginally an
    SBM with Uniform{0,1} block labels, so the PER-LAYER degree MARGINAL law does
    NOT depend on tau (tau only governs the cross-layer alignment of block labels).
    => any statistic that is a function of the per-layer degree sequences ALONE
       (no node correspondence) is tau-blind: the Le Cam two-point witness.
  * The node-ALIGNED inter-layer degree correlation rho_12 = corr_i(k1_i,k2_i)
    (the S2 statistic) DOES recover tau, at rate O_P(n^{-1/2}), when B is
    degree-informative (unequal block row sums, so degree encodes block).

We use a degree-informative B = [[0.30,0.05],[0.05,0.10]] (row sums 0.35 vs 0.15).

Part 1 (RMSE vs n): estimate tau from rho_12 via a once-per-n monotone calibration
curve; show RMSE(tau_hat) ~ C * n^{-1/2} (log-log slope ~ -0.5).
Part 2 (degree-blind separation / Le Cam): at tau_lo=0.0 vs tau_hi=0.8 (same B),
show the per-layer degree distributions coincide (two-sample KS p large) while the
aligned rho_12 separates the two classes (AUC ~ 1) and the best degree-MARGINAL
feature does not (AUC ~ 0.5).

Outputs -> results/identifiability/{rmse_vs_n.csv, slope_fit.json, degree_power.json,
lecam_pair.json}; figures/{identifiability_rmse.pdf, identifiability_degree_blind.pdf}.
"""
import os
import sys
import json
import csv
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import cmsbm as C  # noqa: E402
from sfp import metrics as M  # noqa: E402

RESULTS = os.path.join(HERE, "results", "identifiability")
FIGS = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

SEED = 42
B_INFO = np.array([[0.30, 0.05], [0.05, 0.10]], dtype=float)  # degree-informative
N_GRID = [200, 400, 800, 1600, 3200]
CAL_TAUS = np.linspace(0.0, 0.9, 10)
CAL_REPS = 6
TEST_TAUS = np.linspace(0.05, 0.85, 9)
TEST_REPS = 25


def mean_rho(layers, nodes):
    d = M.interlayer_degree_correlation(layers, nodes)
    vals = [v["pearson"] for v in d.values() if np.isfinite(v["pearson"])]
    return float(np.mean(vals)) if vals else float("nan")


def sample_rho(n, tau, seed):
    layers, nodes, _ = C.sample_cmsbm(n, B_INFO, float(tau), seed=seed)
    return mean_rho(layers, nodes), layers, nodes


def calibrate(n, base_seed):
    """g(tau)=E[rho_12] on a tau grid; returns (rho_sorted, tau_sorted) ascending."""
    rho_means = []
    for ti, t in enumerate(CAL_TAUS):
        vals = [sample_rho(n, t, base_seed + 1000 * ti + r)[0] for r in range(CAL_REPS)]
        rho_means.append(float(np.nanmean(vals)))
    rho = np.array(rho_means)
    order = np.argsort(rho)
    return rho[order], CAL_TAUS[order]


def part1_rmse_vs_n():
    rows = []
    rmse_by_n = {}
    for n in N_GRID:
        t0 = time.time()
        cal_rho, cal_tau = calibrate(n, SEED + 7 * n)
        ses = []
        for ti, t in enumerate(TEST_TAUS):
            for r in range(TEST_REPS):
                rho, _, _ = sample_rho(n, t, SEED + 50000 + 137 * ti + r)
                tau_hat = float(np.interp(rho, cal_rho, cal_tau))
                se = (tau_hat - float(t)) ** 2
                ses.append(se)
                rows.append({"n": n, "tau": float(t), "rep": r, "rho": rho,
                             "tau_hat": tau_hat, "sq_err": se})
        rmse = float(np.sqrt(np.mean(ses)))
        rmse_by_n[n] = rmse
        print(f"[E3 part1] n={n:5d}  RMSE={rmse:.4f}  ({time.time()-t0:.1f}s)", flush=True)
    # slope of log RMSE vs log n
    ns = np.array(sorted(rmse_by_n))
    rm = np.array([rmse_by_n[n] for n in ns])
    slope, intercept = np.polyfit(np.log(ns), np.log(rm), 1)
    fit = {"rmse_by_n": {int(k): v for k, v in rmse_by_n.items()},
           "log_log_slope": float(slope), "log_log_intercept": float(intercept),
           "predicted_slope_prop4": -0.5,
           "interpretation": "slope near -0.5 confirms O(n^{-1/2}) rate of Prop. 4(ii)"}
    with open(os.path.join(RESULTS, "rmse_vs_n.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "tau", "rep", "rho", "tau_hat", "sq_err"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(RESULTS, "slope_fit.json"), "w") as f:
        json.dump(fit, f, indent=2)
    # figure
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(ns, rm, "o-", label="measured RMSE($\\hat\\tau$)")
    ax.loglog(ns, np.exp(intercept) * ns.astype(float) ** slope, "--",
              label=f"fit slope={slope:.2f}")
    ax.loglog(ns, rm[0] * (ns / ns[0]) ** -0.5, ":", color="gray",
              label="$n^{-1/2}$ reference")
    ax.set_xlabel("n (nodes)")
    ax.set_ylabel("RMSE of $\\hat\\tau$ from $S_2$ ($\\rho_{12}$)")
    ax.set_title("E3: inter-layer correlation identifies $\\tau$ at $O(n^{-1/2})$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "identifiability_rmse.pdf"))
    plt.close(fig)
    return fit


def part2_degree_blind(n=1000, M_reps=120, tau_lo=0.0, tau_hi=0.8):
    """Le Cam two-point: degree marginals identical across tau, aligned rho separates."""
    rho_lo, rho_hi = [], []
    feats_lo, feats_hi = [], []          # marginal degree features [mL1,sL1,mL2,sL2]
    deg_l1_lo, deg_l1_hi = [], []        # pooled layer-1 degrees
    deg_l2_lo, deg_l2_hi = [], []
    for r in range(M_reps):
        for tau, rho_acc, feat_acc, dl1, dl2 in (
                (tau_lo, rho_lo, feats_lo, deg_l1_lo, deg_l2_lo),
                (tau_hi, rho_hi, feats_hi, deg_l1_hi, deg_l2_hi)):
            # PAIRED seed across tau_lo/tau_hi within a rep: tau never touches
            # layer 1 (z1 and its edge draws are tau-independent given the seed),
            # so layer-1 degree sequences are bit-identical => the degree-marginal
            # blindness is exact, not a finite-sample KS artifact.
            rho, layers, nodes = sample_rho(n, tau, SEED + 90000 + r)
            rho_acc.append(rho)
            k1 = np.array([d for _, d in layers["layer1"].degree()], dtype=float)
            k2 = np.array([d for _, d in layers["layer2"].degree()], dtype=float)
            feat_acc.append([k1.mean(), k1.std(), k2.mean(), k2.std()])
            dl1.extend(k1.tolist()); dl2.extend(k2.tolist())
    rho_lo, rho_hi = np.array(rho_lo), np.array(rho_hi)
    labels = np.array([0] * M_reps + [1] * M_reps)
    rho_all = np.concatenate([rho_lo, rho_hi])
    auc_rho = float(roc_auc_score(labels, rho_all))
    # best single degree-MARGINAL feature AUC (oriented)
    feats = np.array(feats_lo + feats_hi)
    feat_names = ["mean_deg_L1", "std_deg_L1", "mean_deg_L2", "std_deg_L2"]
    feat_aucs = {}
    for j, name in enumerate(feat_names):
        a = roc_auc_score(labels, feats[:, j])
        feat_aucs[name] = float(max(a, 1 - a))   # orientation-free
    best_deg_auc = max(feat_aucs.values())
    # two-sample KS on pooled per-layer degree distributions (tau_lo vs tau_hi)
    ks_l1 = stats.ks_2samp(deg_l1_lo, deg_l1_hi)
    ks_l2 = stats.ks_2samp(deg_l2_lo, deg_l2_hi)
    out = {
        "n": n, "M_reps_per_class": M_reps, "tau_lo": tau_lo, "tau_hi": tau_hi,
        "B": B_INFO.tolist(),
        "auc_S2_rho_aligned": auc_rho,
        "auc_best_degree_marginal": best_deg_auc,
        "degree_marginal_feature_aucs": feat_aucs,
        "ks_layer1_degree": {"stat": float(ks_l1.statistic), "p": float(ks_l1.pvalue)},
        "ks_layer2_degree": {"stat": float(ks_l2.statistic), "p": float(ks_l2.pvalue)},
        "rho_lo_mean": float(rho_lo.mean()), "rho_hi_mean": float(rho_hi.mean()),
        "interpretation": ("aligned S2 (rho_12) separates tau_lo vs tau_hi (AUC~1) "
                           "while the best degree-MARGINAL feature cannot (AUC~0.5) "
                           "and the per-layer degree distributions are statistically "
                           "indistinguishable (large KS p) -- the Le Cam two-point of "
                           "Prop. 4(i)."),
    }
    with open(os.path.join(RESULTS, "degree_power.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RESULTS, "lecam_pair.json"), "w") as f:
        json.dump({"tau_lo": tau_lo, "tau_hi": tau_hi, "n": n, "B": B_INFO.tolist(),
                   "rho_lo_mean": out["rho_lo_mean"], "rho_hi_mean": out["rho_hi_mean"],
                   "ks_layer1_p": out["ks_layer1_degree"]["p"],
                   "ks_layer2_p": out["ks_layer2_degree"]["p"]}, f, indent=2)
    print(f"[E3 part2] AUC_S2={auc_rho:.3f}  AUC_degree={best_deg_auc:.3f}  "
          f"KS_L1_p={ks_l1.pvalue:.3f}  KS_L2_p={ks_l2.pvalue:.3f}", flush=True)
    # figure: degree dists overlap (left) while rho separates (right)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9, 4))
    bins = np.linspace(min(min(deg_l1_lo), min(deg_l1_hi)),
                       max(max(deg_l1_lo), max(deg_l1_hi)), 30)
    axL.hist(deg_l1_lo, bins=bins, alpha=0.5, density=True, label=f"$\\tau$={tau_lo}")
    axL.hist(deg_l1_hi, bins=bins, alpha=0.5, density=True, label=f"$\\tau$={tau_hi}")
    axL.set_title(f"Layer-1 degree dist (KS p={ks_l1.pvalue:.2f})")
    axL.set_xlabel("degree"); axL.set_ylabel("density"); axL.legend(fontsize=8)
    axR.hist(rho_lo, bins=20, alpha=0.5, label=f"$\\tau$={tau_lo}")
    axR.hist(rho_hi, bins=20, alpha=0.5, label=f"$\\tau$={tau_hi}")
    axR.set_title(f"Aligned $S_2$ ($\\rho_{{12}}$)  AUC={auc_rho:.2f}")
    axR.set_xlabel("$\\rho_{12}$"); axR.set_ylabel("count"); axR.legend(fontsize=8)
    fig.suptitle("E3: degree marginals are $\\tau$-blind; aligned $S_2$ identifies $\\tau$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "identifiability_degree_blind.pdf"))
    plt.close(fig)
    return out


def main():
    t0 = time.time()
    print("== E3: CMSBM identifiability (Prop. 4 empirical confirmation) ==", flush=True)
    fit = part1_rmse_vs_n()
    dp = part2_degree_blind()
    summary = {"part1_slope": fit["log_log_slope"], "rmse_by_n": fit["rmse_by_n"],
               "part2_auc_S2": dp["auc_S2_rho_aligned"],
               "part2_auc_degree": dp["auc_best_degree_marginal"],
               "wallclock_sec": time.time() - t0}
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"== E3 DONE in {time.time()-t0:.1f}s: slope={fit['log_log_slope']:.3f} "
          f"AUC_S2={dp['auc_S2_rho_aligned']:.3f} AUC_deg={dp['auc_best_degree_marginal']:.3f} ==",
          flush=True)


if __name__ == "__main__":
    main()
