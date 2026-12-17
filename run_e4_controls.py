#!/usr/bin/env python3
"""run_e4_controls.py -- two controls requested by the methodology review (2026-09-22):
 1. RANDOM-NOMINATOR anchor: the same nomination protocol (aligned agents, same
    per-layer budgets, same candidate pools/recommender, same seeds) with random
    choices instead of an LLM. Everything the LLM adds beyond the protocol is
    the gap between this anchor and the GABM.
 2. DEGREE-SEQUENCE control for S5: for every simulated layer, 20 erased
    configuration-model draws with the SIMULATED degree sequence; their
    D_lambda2 / D_R against the target tell how much of the spectral/robustness
    divergence is explained by the degree sequence alone.
 3. FLOOR INFLATION: null SD of each functional on a random node half vs on the
    full layer (the floor standardizes half-graph gaps by the full-graph SD).
Outputs: <E4.RESULTS>/controls.json (harness chosen by SFP_HARNESS; the random nominator uses the
same budgets as the GABM of that harness). LLM-free."""
import os, sys, json, signal
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import metrics as M, nulls as N, floor as F, gabm_lazega as GL

class Timeout(Exception): pass
def _alarm(sig, frm): raise Timeout()
signal.signal(signal.SIGALRM, _alarm)

real_layers, nodes, attrs = E4.load_target(); T = E4.jload("target.json")
ref_covers = {ly: M.detect_communities(real_layers[ly], method="greedy", seed=E4.SEED) for ly in E4.LAYERS}
out = {"random_nominator": {"runs": []}, "degree_sequence_control": {}, "floor_inflation": {}}

# ---- 1. random-nominator anchor (18 runs, same cells/seeds as the grid) ----
for richness in E4.RICHNESS:
    for rec in E4.RECOMMENDER:
        for seed in E4.SEEDS:
            name = f"{richness}/{'on' if rec else 'off'} s{seed}"
            signal.alarm(180)
            try:
                mc = GL.MockClient(model="random", seed=seed)
                sim, meta = GL.run_gabm_lazega(mc, real_layers, nodes, attrs, seed=seed, persona_richness=richness, recommender=rec, **E4.harness_kwargs())
                prof = E4.profile(sim, real_layers, nodes, T, ref_covers)
                out["random_nominator"]["runs"].append({"cell": f"{richness}/{'on' if rec else 'off'}", "richness": richness, "recommender": rec, "seed": seed,
                                                        "S": prof["S"], "per_layer": {ly: {k: prof["per_layer"][ly][k] for k in ("S1", "S3", "S4", "S5", "S5_lambda2", "S5_R", "edges")} for ly in E4.LAYERS},
                                                        "edges": meta["edges"]})
                print(f"random {name}: " + " ".join(f"{c}={prof['S'][c]:.2f}" for c in E4.COMPONENTS), flush=True)
            except Timeout:
                print(f"random {name}: TIMEOUT, skipped", flush=True)
            finally:
                signal.alarm(0)
runs = out["random_nominator"]["runs"]
out["random_nominator"]["mean"] = {c: float(np.nanmean([r["S"][c] for r in runs])) for c in E4.COMPONENTS}
out["random_nominator"]["by_cell"] = {cell: {c: float(np.nanmean([r["S"][c] for r in runs if r["cell"] == cell])) for c in E4.COMPONENTS} for cell in sorted({r["cell"] for r in runs})}
out["random_nominator"]["n_runs"] = len(runs)

# ---- 2. degree-sequence control on the real GABM runs ----
GR = os.path.join(E4.RESULTS, "graphs")
for fn in sorted(os.listdir(GR)):
    if not fn.endswith(".profile.json"): continue
    r = E4.jload(os.path.join("graphs", fn)); name = r["name"]
    sim = E4.load_graphs(name, nodes)
    rec = {"cell": r["cell"], "seed": r["seed"], "model": r["model"], "layers": {}}
    for ly in E4.LAYERS:
        G = sim[ly]; sd = T["layers"][ly]["null_sd"]; phi_r = T["layers"][ly]["phi"]
        d_sim = {k: r["profile"]["per_layer"][ly]["D"][k] for k in ("lambda2", "R_targ")}
        d_cm = {"lambda2": [], "R_targ": []}
        for b in range(20):
            C = N.config_model_sample(G, 5000 + b); C.add_nodes_from(nodes)
            d_cm["lambda2"].append(M.standardized_divergence(M.algebraic_connectivity(C, seed=E4.SEED), phi_r["lambda2"], sd["lambda2"]))
            d_cm["R_targ"].append(M.standardized_divergence(M.robustness_index(C, "targeted"), phi_r["R_targ"], sd["R_targ"]))
        degs = sorted((d for _, d in G.degree()), reverse=True)
        rec["layers"][ly] = {"D_lambda2_sim": d_sim["lambda2"], "D_lambda2_config_same_degrees": float(np.nanmean(d_cm["lambda2"])),
                             "D_R_sim": d_sim["R_targ"], "D_R_config_same_degrees": float(np.nanmean(d_cm["R_targ"])),
                             "k_min": int(degs[-1]), "k_max": int(degs[0]), "k_sd": float(np.std(degs))}
    out["degree_sequence_control"][name] = rec
    print(f"degctl {name}: " + " ".join(f"{ly[:3]}: lam2 {rec['layers'][ly]['D_lambda2_sim']:.1f}->{rec['layers'][ly]['D_lambda2_config_same_degrees']:.1f}" for ly in E4.LAYERS), flush=True)
for ly in E4.LAYERS:
    degs = sorted((d for _, d in real_layers[ly].degree()), reverse=True)
    out["degree_sequence_control"][f"target_{ly}"] = {"k_min": int(degs[-1]), "k_max": int(degs[0]), "k_sd": float(np.std(degs))}

# ---- 3. floor inflation: null sd on halves vs full ----
for ly in E4.LAYERS:
    G = real_layers[ly]; full = T["layers"][ly]["null_sd"]
    ratios = {k: [] for k in ("r_deg", "beta", "lambda2", "R_targ")}
    for s in range(5):
        a, b = F.random_node_split(nodes, seed=9000 + s)
        for half in (a, b):
            H = G.subgraph(half).copy()
            rows = N.ensemble_single(H, n_samples=100, base_seed=42 + s)
            for k in ratios:
                ratios[k].append(N.summarize(rows[k])["sd"] / full[k] if full[k] > 0 else float("nan"))
    out["floor_inflation"][ly] = {k: float(np.nanmean(v)) for k, v in ratios.items()}
    print(f"floor inflation {ly}: " + " ".join(f"{k}={out['floor_inflation'][ly][k]:.2f}" for k in ratios), flush=True)
E4.jdump(out, "controls.json"); print("controls.json written")
