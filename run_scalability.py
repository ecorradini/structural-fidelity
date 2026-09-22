#!/usr/bin/env python3
"""run_scalability.py -- cost of each SFP functional and of one null draw as a
function of n on synthetic 2-layer multiplexes (CMSBM-like, mean degree ~ 10),
n = 1e2 ... 1e5. LLM-free. Output: results/scalability/timings.json (+ csv).
Community detection uses Louvain at scale (greedy modularity is O(n^2) in
networkx and is reported separately up to n = 1e4)."""
import os, sys, json, time, csv, datetime
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import metrics as M, nulls as N
RES = os.path.join(HERE, "results", "scalability"); os.makedirs(RES, exist_ok=True)
SEED = 42; KBAR = 10.0
SIZES = [100, 1000, 10000, 100000]


def synth_multiplex(n, tau=0.8, seed=SEED):
    rng = np.random.default_rng(seed)
    z1 = rng.integers(0, 2, n); c = rng.random(n) < tau; w = rng.integers(0, 2, n); z2 = np.where(c, z1, w)
    p_in, p_out = 1.5 * KBAR / n, 0.5 * KBAR / n
    layers = {}
    for ly, z in (("L1", z1), ("L2", z2)):
        G = nx.Graph(); G.add_nodes_from(range(n))
        # sparse sampling: expected m = n*KBAR/2
        m = int(n * KBAR / 2)
        u = rng.integers(0, n, 3 * m); v = rng.integers(0, n, 3 * m)
        keep = (u != v) & (rng.random(3 * m) < np.where(z[u] == z[v], p_in, p_out) / (p_in + p_out) * 2 * 0.5)
        E = set(); 
        for a, b in zip(u[keep], v[keep]):
            if len(E) >= m: break
            E.add((min(a, b), max(a, b)))
        G.add_edges_from(E)
        for i in range(n):
            G.nodes[i]["attr"] = str(z[i])
        layers[ly] = G
    return layers, list(range(n))


def timeit(fn):
    t = time.perf_counter(); v = fn(); return time.perf_counter() - t, v


def main():
    rows = []
    for n in SIZES:
        layers, nodes = synth_multiplex(n); G = layers["L1"]
        row = {"n": n, "m_per_layer": G.number_of_edges()}
        row["t_r_deg"], _ = timeit(lambda: M.degree_assortativity(G))
        row["t_r_a"], _ = timeit(lambda: M.attribute_assortativity(G, "attr"))
        row["t_beta"], _ = timeit(lambda: M.friendship_paradox_beta(G))
        row["t_lambda2"], _ = timeit(lambda: M.algebraic_connectivity(G, seed=SEED))
        row["t_R_targ"], _ = timeit(lambda: M.robustness_index(G, "targeted"))
        row["t_R_rand_20"], _ = timeit(lambda: M.robustness_index(G, "random", reps=20))
        row["t_louvain"], comm = timeit(lambda: [set(c) for c in nx.community.louvain_communities(G, seed=SEED)])
        row["t_S3_vs_cover"], _ = timeit(lambda: M.community_overlap_S3(G, comm, nodes, method="lpa", seed=SEED))
        if n <= 10000:
            row["t_greedy_modularity"], _ = timeit(lambda: M.detect_communities(G, method="greedy"))
        else:
            row["t_greedy_modularity"] = float("nan")
        row["t_S2_profile"], _ = timeit(lambda: M.multiplex_profile_vector(layers, nodes))
        row["t_config_null_draw"], _ = timeit(lambda: N.config_model_sample(G, SEED))
        row["t_layer_shuffle_draw"], _ = timeit(lambda: N.layer_shuffle_sample(layers, nodes, SEED))
        rows.append(row)
        print(f"[{datetime.datetime.now():%H:%M:%S}] n={n}: " + " ".join(f"{k[2:]}={v:.2f}s" for k, v in row.items() if k.startswith("t_")), flush=True)
        with open(os.path.join(RES, "timings.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
    with open(os.path.join(RES, "timings.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
