#!/usr/bin/env python3
"""Permutation version of the two-factor analysis of the E4 grid (persona richness x recommender,
seeds as replicates; reference model only): the F statistics of the balanced two-way ANOVA are
recomputed under 20,000 random permutations of the 18 run values (Manly's unrestricted permutation),
giving distribution-free p-values next to the parametric ones. LLM-free.
Output: <E4.RESULTS>/anova_perm.json (harness chosen by SFP_HARNESS)"""
import os, sys, csv, json, itertools
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
R = E4.RESULTS
rows = [r for r in csv.DictReader(open(os.path.join(R, "profiles.csv"))) if r["model"] == "gpt-4o-mini"]
A = ["none", "demographic", "rich"]; B = ["off", "on"]
def norm_rec(v): return "on" if str(v).lower() in ("true", "on", "1") else "off"
def F_stats(y, a_idx, b_idx):
    y = np.asarray(y, float); nA, nB = len(A), len(B); n = len(y); rep = n // (nA * nB)
    g = y.mean(); ma = np.array([y[a_idx == i].mean() for i in range(nA)]); mb = np.array([y[b_idx == j].mean() for j in range(nB)])
    mab = np.array([[y[(a_idx == i) & (b_idx == j)].mean() for j in range(nB)] for i in range(nA)])
    ssA = nB * rep * ((ma - g) ** 2).sum(); ssB = nA * rep * ((mb - g) ** 2).sum()
    ssAB = rep * sum((mab[i, j] - ma[i] - mb[j] + g) ** 2 for i in range(nA) for j in range(nB))
    ssE = sum(((y[(a_idx == i) & (b_idx == j)] - mab[i, j]) ** 2).sum() for i in range(nA) for j in range(nB))
    dfA, dfB, dfAB, dfE = nA - 1, nB - 1, (nA - 1) * (nB - 1), n - nA * nB
    return {"richness": (ssA / dfA) / (ssE / dfE), "recommender": (ssB / dfB) / (ssE / dfE), "interaction": (ssAB / dfAB) / (ssE / dfE)}, (dfA, dfB, dfAB, dfE)
a_idx = np.array([A.index(r["richness"]) for r in rows]); b_idx = np.array([B.index(norm_rec(r["recommender"])) for r in rows])
rng = np.random.default_rng(0); NPERM = 20000; out = {"n_runs": len(rows), "n_perm": NPERM, "components": {}}
for c in ["S1", "S2", "S3", "S4", "S5"]:
    y = np.array([float(r[c]) for r in rows]); F, (dfA, dfB, dfAB, dfE) = F_stats(y, a_idx, b_idx)
    pp = {"richness": stats.f.sf(F["richness"], dfA, dfE), "recommender": stats.f.sf(F["recommender"], dfB, dfE), "interaction": stats.f.sf(F["interaction"], dfAB, dfE)}
    cnt = {k: 0 for k in F}
    for _ in range(NPERM):
        Fp, _d = F_stats(rng.permutation(y), a_idx, b_idx)
        for k in F: cnt[k] += Fp[k] >= F[k]
    out["components"][c] = {k: {"F": float(F[k]), "p_param": float(pp[k]), "p_perm": float((cnt[k] + 1) / (NPERM + 1))} for k in F}
    print(c, {k: (round(F[k], 1), round(pp[k], 3), round(out["components"][c][k]["p_perm"], 4)) for k in F}, flush=True)
json.dump(out, open(os.path.join(R, "anova_perm.json"), "w"), indent=1)
