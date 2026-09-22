#!/usr/bin/env python3
"""S3 sensitivity to the community detector (review request): S3 = ½[(1−NMI)+(1−Ω)] is recomputed for every
cell of the reference-model grid with three detectors (greedy modularity = the paper's choice, Louvain,
asynchronous label propagation). Each detector defines its own reference partition on the real layer, its
own configuration-model null (50 draws, scored against that partition) and its own split-half floor (the
150 node bipartitions of the sandwich), and the verdict is re-issued with the rule of the paper. LLM-free;
reads the saved simulated multiplexes. Output: results/gabm_lazega/s3_detectors.json"""
import os, sys, json, glob
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import metrics as M, nulls as N, floor as F
R = os.path.join(HERE, "results", "gabm_lazega"); METHODS = ("greedy", "louvain", "lpa"); N_NULL = 50
real_layers, nodes, attrs = E4.load_target(); nodes = list(nodes)
cells = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]
def load_sim(cell, seed, model="gpt-4o-mini"):
    rich, rec = cell.split("/"); f = os.path.join(R, "graphs", f"{rich}_{rec}_s{seed}_{model}.json")
    d = json.load(open(f)); out = {}
    for ly in E4.LAYERS:
        G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from([tuple(e) for e in d[ly]]); out[ly] = G
    return out
out = {"n_null": N_NULL, "methods": {}}
for method in METHODS:
    ref = {ly: M.detect_communities(real_layers[ly], method=method, seed=E4.SEED) for ly in E4.LAYERS}
    def s3_of(sim):
        return float(np.mean([M.community_overlap_S3(sim[ly], ref[ly], nodes, method=method, seed=E4.SEED)["S3"] for ly in E4.LAYERS]))
    null_raw = []
    for s in range(N_NULL):
        sim = {ly: N.config_model_sample(real_layers[ly], E4.SEED + 500 + s) for ly in E4.LAYERS}
        for ly in E4.LAYERS: sim[ly].add_nodes_from(nodes)
        null_raw.append(s3_of(sim))
    floor_raw = []
    for s in range(E4.N_FLOOR_SPLITS):
        a, b = F.random_node_split(nodes, seed=7000 + s); vals = []
        for ly in E4.LAYERS:
            G = real_layers[ly]; GA, GB = G.subgraph(a).copy(), G.subgraph(b).copy()
            s3a = M.community_overlap_S3(GA, ref[ly], list(a), method=method, seed=E4.SEED)["S3"]
            s3b = M.community_overlap_S3(GB, ref[ly], list(b), method=method, seed=E4.SEED)["S3"]
            vals.append(np.nanmean([s3a, s3b]))
        floor_raw.append(float(np.nanmean(vals)))
    res = {"n_communities_ref": {ly: len(ref[ly]) for ly in E4.LAYERS},
           "modularity_ref": {ly: float(nx.community.modularity(real_layers[ly], ref[ly])) for ly in E4.LAYERS},
           "null": {"median": float(np.median(null_raw)), "raw": null_raw},
           "floor": {"median": float(np.median(floor_raw)), "q05": float(np.percentile(floor_raw, 5)), "q95": float(np.percentile(floor_raw, 95)), "raw": floor_raw}, "cells": {}}
    for cell in cells:
        vals = [s3_of(load_sim(cell, seed)) for seed in E4.SEEDS]
        v = E4.verdicts(vals, floor_raw, null_raw); v["values"] = vals; v["mean"] = float(np.mean(vals)); res["cells"][cell] = v
    out["methods"][method] = res
    print(method, "ref sizes", res["n_communities_ref"], "Q", {k: round(q, 2) for k, q in res["modularity_ref"].items()}, "null med %.3f floor med %.3f [%.2f,%.2f]" % (res["null"]["median"], res["floor"]["median"], res["floor"]["q05"], res["floor"]["q95"]))
    for cell in cells: print("   ", cell, "S3=%.3f c=%.2f d=%.2f %s" % (res["cells"][cell]["mean"], res["cells"][cell]["c"], res["cells"][cell]["d_null"], res["cells"][cell]["verdict"]), flush=True)
json.dump(out, open(os.path.join(R, "s3_detectors.json"), "w"), indent=1)
