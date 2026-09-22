#!/usr/bin/env python3
"""Kernel-bandwidth sensitivity of the two MMD baselines (review request): degree-MMD and clustering-MMD
are recomputed with the median-heuristic bandwidth multiplied by 0.5, 1 and 2, each with its own
configuration-model null (20 draws per layer), split-half floor (150 bipartitions) and verdict, on the
two persona cells of the reference model. LLM-free. Output: results/gabm_lazega/bandwidth.json"""
import os, sys, json
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import nulls as N, floor as F, baselines as B
R = os.path.join(HERE, "results", "gabm_lazega")
real_layers, nodes, attrs = E4.load_target(); nodes = list(nodes)
FUNCS = {"degree_mmd": lambda G, H: B.degree_mmd(G, H)["mmd2"], "clustering_mmd": B.clustering_mmd}
def load_sim(cell, seed):
    rich, rec = cell.split("/"); d = json.load(open(os.path.join(R, "graphs", f"{rich}_{rec}_s{seed}_gpt-4o-mini.json"))); out = {}
    for ly in E4.LAYERS:
        G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from([tuple(e) for e in d[ly]]); out[ly] = G
    return out
out = {}
for factor in (0.5, 1.0, 2.0):
    B.BW_FACTOR = factor; res = {}
    for name, fn in FUNCS.items():
        null_raw = [float(np.mean([fn(N.config_model_sample(real_layers[ly], E4.SEED + 500 + s), real_layers[ly]) for ly in E4.LAYERS])) for s in range(20)]
        floor_raw = []
        for s in range(E4.N_FLOOR_SPLITS):
            a, b = F.random_node_split(nodes, seed=7000 + s)
            floor_raw.append(float(np.mean([fn(real_layers[ly].subgraph(a).copy(), real_layers[ly].subgraph(b).copy()) for ly in E4.LAYERS])))
        cells = {}
        for cell in ("demographic/off", "rich/off"):
            vals = [float(np.mean([fn(load_sim(cell, seed)[ly], real_layers[ly]) for ly in E4.LAYERS])) for seed in E4.SEEDS]
            v = E4.verdicts(vals, floor_raw, null_raw); v["mean"] = float(np.mean(vals)); cells[cell] = v
        res[name] = {"null_median": float(np.median(null_raw)), "floor_median": float(np.median(floor_raw)), "cells": cells}
        print(f"x{factor} {name}: null {res[name]['null_median']:.4f} floor {res[name]['floor_median']:.4f} | " + " ; ".join(f"{c}: {cells[c]['mean']:.4f} c={cells[c]['c']:.2f} d={cells[c]['d_null']:.2f} {cells[c]['verdict']}" for c in cells), flush=True)
    out[str(factor)] = res
json.dump(out, open(os.path.join(R, "bandwidth.json"), "w"), indent=1)
