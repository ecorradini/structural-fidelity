#!/usr/bin/env python3
"""run_e4_baseline_calibration.py -- give every baseline the SAME null + floor
treatment as the SFP components (requested by the EIC and R3 reviews).
For each layer and each baseline distance b(sim, real):
  null  : b(configuration-model draw of the target, target), 20 draws
  floor : b(real half A, real half B), 150 node bipartitions (same seeds as the SFP floor)
  runs  : b(simulated layer, target layer) for every saved E4 run
Verdicts use the same rule as the SFP (uniform-c mean over seeds vs Irwin-Hall
0.95 quantile; PASS also requires beating the null). Also standardizes the E2
sweep baselines by their own null SD. Output: results/gabm_lazega/baselines_calibrated.json,
results/sensitivity_full/baselines_nullsd.json. LLM-free."""
import os, sys, json, csv, datetime
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import metrics as M, nulls as N, floor as F, baselines as B, data, rewire
import run_e2b_noncanonical as E2B

BASELINES = ["degree_mmd", "idgg", "clustering_mmd", "netlsd", "portrait", "dmeasure"]
def bvals(G, H):
    r = B.structural_baselines(G, H, seed=E4.SEED); return {k: r[k] for k in BASELINES}

def log(m): print(f"[{datetime.datetime.now():%H:%M:%S}] {m}", flush=True)

real_layers, nodes, attrs = E4.load_target()
out = {"null": {}, "floor": {}, "runs": {}, "verdicts": {}, "n_null": 20, "n_floor": E4.N_FLOOR_SPLITS}
for ly in E4.LAYERS:
    G = real_layers[ly]
    null = {k: [] for k in BASELINES}
    for s in range(20):
        C = N.config_model_sample(G, E4.SEED + 500 + s); C.add_nodes_from(nodes)
        v = bvals(C, G)
        for k in BASELINES: null[k].append(v[k])
    fl = {k: [] for k in BASELINES}
    for s in range(E4.N_FLOOR_SPLITS):
        a, b = F.random_node_split(nodes, seed=7000 + s)
        v = bvals(G.subgraph(a).copy(), G.subgraph(b).copy())
        for k in BASELINES: fl[k].append(v[k])
    out["null"][ly] = null; out["floor"][ly] = fl
    log(f"{ly}: null+floor done")
GR = os.path.join(E4.RESULTS, "graphs")
for fn in sorted(os.listdir(GR)):
    if not fn.endswith(".profile.json"): continue
    r = E4.jload(os.path.join("graphs", fn)); sim = E4.load_graphs(r["name"], nodes)
    out["runs"][r["name"]] = {"cell": r["cell"], "seed": r["seed"], "model": r["model"],
                              "per_layer": {ly: bvals(sim[ly], real_layers[ly]) for ly in E4.LAYERS}}
log(f"{len(out['runs'])} runs scored")
# verdicts per cell x baseline (layer-averaged values; floor = layer-averaged floor draws; null = layer-averaged null draws)
cells = {}
for name, r in out["runs"].items():
    cells.setdefault((r["cell"], r["model"]), []).append(r)
for (cell, model), rs in cells.items():
    out["verdicts"][f"{cell}|{model}"] = {}
    for k in BASELINES:
        vals = [float(np.nanmean([r["per_layer"][ly][k] for ly in E4.LAYERS])) for r in rs]
        floor_raw = [float(np.nanmean([out["floor"][ly][k][i] for ly in E4.LAYERS])) for i in range(E4.N_FLOOR_SPLITS)]
        null_raw = [float(np.nanmean([out["null"][ly][k][i] for ly in E4.LAYERS])) for i in range(20)]
        v = E4.verdicts(vals, floor_raw, null_raw); v["mean"] = float(np.nanmean(vals)); v["floor_median"] = float(np.nanmedian(floor_raw)); v["null_mean"] = float(np.nanmean(null_raw))
        out["verdicts"][f"{cell}|{model}"][k] = v
E4.jdump(out, "baselines_calibrated.json")
for key, d in out["verdicts"].items():
    if key.endswith("gpt-4o-mini"):
        print(key, " ".join(f"{k}:{d[k]['verdict'][:4]}(c={d[k]['c']:.2f},d={d[k]['d_null']:.2f})" for k in BASELINES))
# ---- E2 sweep baselines in null-SD units ----
sw = {}
for name, G0 in (("aarhus_lunch", data.load_aarhus()[0]["lunch"]), ("asnr_macaque_grooming", E2B.load_macaque_grooming())):
    null = {k: [] for k in BASELINES}
    for s in range(200):
        C = N.config_model_sample(G0, E4.SEED + 1 + s); v = bvals(C, G0)
        for k in BASELINES: null[k].append(v[k])
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", "sensitivity_full", f"{name}_sweep.csv"))))
    sw[name] = {"null_mean": {k: float(np.nanmean(null[k])) for k in BASELINES}, "null_sd": {k: float(np.nanstd(null[k], ddof=1)) for k in BASELINES}, "steps": []}
    for r in rows:
        st = {"step": r["step"], "r_deg": float(r["r_deg"])}
        for k in BASELINES:
            v = float(r[k]); sd = sw[name]["null_sd"][k]
            st[f"{k}_nullsd"] = (v - sw[name]["null_mean"][k]) / sd if sd > 0 else float("nan")
        sw[name]["steps"].append(st)
    print(name, "max |z| over sweep:", {k: round(max(abs(s_[f'{k}_nullsd']) for s_ in sw[name]["steps"]), 2) for k in BASELINES})
with open(os.path.join(HERE, "results", "sensitivity_full", "baselines_nullsd.json"), "w") as fh:
    json.dump(sw, fh, indent=1)
log("done")
