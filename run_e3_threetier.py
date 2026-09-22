#!/usr/bin/env python3
"""run_e3_threetier.py -- E3 part 2 redone (2026-09-22): the three-tier
separation in CMSBM(n, B, tau).

Tier 0 (single-layer statistics): every functional of ONE layer (degree
   mean/sd, clustering, transitivity, lambda2, degree assortativity, and the
   SFP single-layer components) has a tau-invariant law  -> AUC = 0.5.
Tier 1 (unaligned cross-layer statistics): comparisons of the two layers'
   marginals (|d mean degree|, |d clustering|, KS between the two degree
   distributions, |d lambda2|) carry weak tau information through the shared
   block sizes -> AUC noticeably above 0.5 but far from 1.
Tier 2 (aligned statistic): the node-aligned inter-layer degree correlation
   rho_12 (core of S2) -> AUC = 1.
Also replaces the old E3b: a GRAPH-LEVEL permutation test of the layer-2
degree marginal (per-graph statistics, 120 vs 120 graphs) instead of a KS
test on 120,000 pooled, dependent degrees.
Outputs: results/identifiability/threetier.json
"""
import os, sys, json, datetime
import numpy as np, networkx as nx
from scipy import stats
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "identifiability"); os.makedirs(RESULTS, exist_ok=True)
SEED = 42
N, REPS = 1000, 120
TAU_LO, TAU_HI = 0.0, 0.8
B = np.array([[0.30, 0.05], [0.05, 0.10]])
rng = np.random.default_rng(SEED)


FIXED = "--fixed" in sys.argv   # fixed block sizes (n/2 per block in both layers): Part (iii) variant


def sample(n, tau):
    if FIXED:
        z1 = np.zeros(n, dtype=int); z1[rng.permutation(n)[: n // 2]] = 1
        m = int(round((1 - tau) * n / 4)); ones = np.flatnonzero(z1 == 1); zeros = np.flatnonzero(z1 == 0)
        z2 = z1.copy(); z2[rng.choice(ones, m, replace=False)] = 0; z2[rng.choice(zeros, m, replace=False)] = 1
    else:
        z1 = rng.integers(0, 2, n); c = rng.random(n) < tau; w = rng.integers(0, 2, n); z2 = np.where(c, z1, w)
    out = []
    for z in (z1, z2):
        P = B[z][:, z]; U = rng.random((n, n)); Mx = np.triu(U < P, 1); Mx = Mx | Mx.T
        out.append(Mx.astype(np.int8))
    return out, z1, z2


def lam2(A):
    G = nx.from_numpy_array(A)
    L = laplacian(nx.to_scipy_sparse_array(G).astype(float))
    vals = eigsh(L, k=2, which="SM", return_eigenvectors=False)
    return float(sorted(vals)[1])


def single_feats(A):
    k = A.sum(1).astype(float); G = nx.from_numpy_array(A)
    return {"mean_deg": k.mean(), "sd_deg": k.std(), "avg_clustering": nx.average_clustering(G),
            "transitivity": nx.transitivity(G), "lambda2": lam2(A),
            "deg_assortativity": nx.degree_assortativity_coefficient(G),
            "max_deg": float(k.max())}


def auc(a, b):
    u = stats.mannwhitneyu(b, a).statistic / (len(a) * len(b)); return float(max(u, 1 - u))


def main():
    t0 = datetime.datetime.now()
    rows = {TAU_LO: [], TAU_HI: []}
    for tau in (TAU_LO, TAU_HI):
        for r in range(REPS):
            (A1, A2), z1, z2 = sample(N, tau)
            f1, f2 = single_feats(A1), single_feats(A2)
            k1, k2 = A1.sum(1), A2.sum(1)
            row = {f"L1_{k}": v for k, v in f1.items()}; row.update({f"L2_{k}": v for k, v in f2.items()})
            row["X_absdiff_mean_deg"] = abs(f1["mean_deg"] - f2["mean_deg"])
            row["X_absdiff_clustering"] = abs(f1["avg_clustering"] - f2["avg_clustering"])
            row["X_absdiff_lambda2"] = abs(f1["lambda2"] - f2["lambda2"])
            row["X_ks_degrees"] = float(stats.ks_2samp(k1, k2).statistic)
            row["A_rho12_aligned"] = float(np.corrcoef(k1, k2)[0, 1])
            rows[tau].append(row)
            if r % 20 == 0:
                print(f"[{datetime.datetime.now():%H:%M:%S}] tau={tau} rep {r}", flush=True)
    keys = list(rows[TAU_LO][0].keys())
    tiers = {}
    for k in keys:
        tier = "tier0_single_layer" if k[:3] in ("L1_", "L2_") else ("tier1_cross_layer_unaligned" if k.startswith("X_") else "tier2_aligned")
        tiers.setdefault(tier, {})[k] = auc([r[k] for r in rows[TAU_LO]], [r[k] for r in rows[TAU_HI]])
    # graph-level test of the layer-2 degree marginal (replaces pooled KS of E3b)
    per_graph = {}
    for k in ("L2_mean_deg", "L2_sd_deg", "L2_max_deg"):
        a = np.array([r[k] for r in rows[TAU_LO]]); b = np.array([r[k] for r in rows[TAU_HI]])
        obs = abs(a.mean() - b.mean()); pooled = np.concatenate([a, b]); cnt = 0; P = 5000
        prng = np.random.default_rng(1)
        for _ in range(P):
            prng.shuffle(pooled); cnt += abs(pooled[:REPS].mean() - pooled[REPS:].mean()) >= obs
        per_graph[k] = {"mannwhitney_p": float(stats.mannwhitneyu(a, b).pvalue), "permutation_p": float((cnt + 1) / (P + 1)),
                        "mean_lo": float(a.mean()), "mean_hi": float(b.mean())}
    out = {"n": N, "reps_per_class": REPS, "tau_lo": TAU_LO, "tau_hi": TAU_HI, "B": B.tolist(),
           "auc_by_tier": tiers,
           "summary": {t: {"min": float(min(v.values())), "max": float(max(v.values()))} for t, v in tiers.items()},
           "graph_level_test_layer2_marginal": per_graph,
           "auc_null_sd_approx": float(np.sqrt((1 / 12) * (1 / REPS + 1 / REPS))),
           "runtime_s": (datetime.datetime.now() - t0).total_seconds()}
    out["fixed_block_sizes"] = FIXED
    with open(os.path.join(RESULTS, "threetier_fixed.json" if FIXED else "threetier.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for t, v in tiers.items():
        print(t, {k: round(x, 3) for k, x in v.items()})
    print("graph-level layer-2 marginal test:", per_graph)


if __name__ == "__main__":
    main()
