#!/usr/bin/env python3
"""Who receives the nominations (LLM-free). In the nomination harness every agent's own
nominations are fixed by its budget, so degree minus budget is the number of nominations
it received (up to simultaneous mutual picks): the part of the degree sequence the
nominators chose. For every saved run of the harness chosen by SFP_HARNESS (reference
model and the two LLM-free nominators) and per layer: spread of the received
nominations, Spearman correlation with the node identifier (Lazega numbers lawyers by
status and seniority, partners 1-36 first, so a preference for particular numbers is a
preference for a seniority rank), correlation with the real in-degree, and the expected
share of partners among the fifteen most nominated (ties at the cut broken at random).
Output: <E4.RESULTS>/nominations.json"""
import os, sys, json
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import data, gabm_lazega as GL

real_layers, nodes, attrs = E4.load_target(); nodes = list(nodes)
out_deg = data.load_lazega_out_degrees(); in_deg = data.load_lazega_out_degrees("in")
ids = np.array(nodes, float)
partner = np.array([attrs[i]["status"] == "1" for i in nodes], float)
CELLS = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]


def top_partner_share(x, k=15):
    x = np.asarray(x, float); t = np.sort(x)[::-1][k - 1]
    above, tied = x > t, x == t
    return float((partner[above].sum() + (k - above.sum()) * partner[tied].mean()) / k)


def stats_of(sim, seed):
    B = GL.choice_budgets(real_layers, nodes, seed, **({"mode": "outdeg", "out_degrees": out_deg} if E4.HARNESS == "outdeg" else {}))
    res = {}
    for ly in E4.LAYERS:
        x = np.array([sim[ly].degree(i) - B[ly][i] for i in nodes], float)
        r = np.array([in_deg[ly][i] for i in nodes], float)
        res[ly] = {"sd": float(x.std()), "spearman_id": float(stats.spearmanr(x, ids)[0]),
                   "corr_real_in": float(np.corrcoef(x, r)[0, 1]), "partner_share_top15": top_partner_share(x)}
    return res


def mean_over(rows):
    return {ly: {k: float(np.mean([r[ly][k] for r in rows])) for k in ("sd", "spearman_id", "corr_real_in", "partner_share_top15")} for ly in E4.LAYERS}


out = {"harness": E4.HARNESS,
       "target": {ly: {"sd": float(np.std([in_deg[ly][i] for i in nodes])),
                       "spearman_id": float(stats.spearmanr([in_deg[ly][i] for i in nodes], ids)[0]),
                       "partner_share_top15": top_partner_share([in_deg[ly][i] for i in nodes])} for ly in E4.LAYERS},
       "llm": {}, "random": {}, "similarity": {}}
runs = [r for r in E4.load_runs() if r["model"] == E4.MAIN_MODEL]
for cell in CELLS:
    rows = [stats_of(E4.load_graphs(r["name"], nodes), r["seed"]) for r in runs if r["cell"] == cell]
    if rows:
        out["llm"][cell] = mean_over(rows)
for cell in CELLS:
    rich, rec = cell.split("/"); rec = rec == "on"
    for key, make in (("random", lambda s: GL.MockClient(model="random", seed=s)),
                      ("similarity", lambda s: GL.SimilarityClient(attrs, rich, seed=s))):
        if key == "similarity" and rich == "none":
            continue
        rows = []
        for seed in E4.SEEDS:
            sim, _ = GL.run_gabm_lazega(make(seed), real_layers, nodes, attrs, seed=seed, persona_richness=rich, recommender=rec, **E4.harness_kwargs())
            rows.append(stats_of(sim, seed))
        out[key][cell] = mean_over(rows)
E4.jdump(out, "nominations.json")
print("target:", {ly: {k: round(v, 2) for k, v in d.items()} for ly, d in out["target"].items()})
for key in ("llm", "random", "similarity"):
    for cell, d in out[key].items():
        print(f"{key:10s} {cell:16s} " + " | ".join(f"{ly[:3]} sd {v['sd']:.1f} rho_id {v['spearman_id']:+.2f} r_in {v['corr_real_in']:+.2f} P15 {v['partner_share_top15']:.2f}" for ly, v in d.items()))
