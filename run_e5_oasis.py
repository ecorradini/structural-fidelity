#!/usr/bin/env python3
"""
E5: Apply the SFP to a NATIVE OASIS output (blocker B1, cheap pilot).

OASIS (a real LLM-agent social simulator) was run for ~111 agents over 4 steps
(sims/oasis/run_pilot.py); its SQLite social graph was exported to per-layer
edge lists (sims/oasis/extract_multiplex.py). Here we feed that genuine
LLM-agent multiplex through the SFP, demonstrating end to end that the metric
is simulator-agnostic (it consumes any multiplex edge list, no white-box
access) and that S4 (friendship paradox) and S5 (spectral/percolation) -- the
components dropped from the n=80 GABM table for noise -- produce stable
null-calibrated values on a native system output.

This is a PIPELINE-VALIDATION pilot, not a fidelity verdict: with no
platform-matched real X/Reddit reference in hand we report the OASIS multiplex's
SFP structural fingerprint (each component's value and its position, in null
standard deviations, relative to a degree-preserving configuration-model null).
A full sim-vs-real comparison at the 10^4-10^6 scale is the next step.

Deterministic given the exported edge lists. Outputs ->
results/oasis/sfp_profile.json.
"""
import os, sys, json
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import metrics as M, nulls as N  # noqa: E402

EDGES = os.path.join(HERE, "sims", "oasis", "results", "edges")
OUT = os.path.join(HERE, "results", "oasis")
LAYERS = ["repost", "quote", "like"]      # follow layer was empty in the pilot
SEED = 42
N_NULL = 200
FUNCS = ["r_deg", "beta", "lambda2", "pc"]


def load_layer(name):
    G = nx.Graph()
    with open(os.path.join(EDGES, f"{name}.edges")) as f:
        for line in f:
            u, v = line.split()
            G.add_edge(u, v)
    return G


def z_vs_null(G, value, func):
    ens = N.ensemble_single(G, attr=None, n_samples=N_NULL, base_seed=SEED, sampler="config")
    s = N.summarize(ens[func])
    sd = s["sd"] if s["sd"] and np.isfinite(s["sd"]) and s["sd"] > 0 else float("nan")
    return (value - s["mean"]) / sd if np.isfinite(sd) else float("nan"), s["mean"], sd


def main():
    os.makedirs(OUT, exist_ok=True)
    layers = {ly: load_layer(ly) for ly in LAYERS}
    nodes = sorted(set().union(*[set(G.nodes()) for G in layers.values()]))
    sizes = {ly: (G.number_of_nodes(), G.number_of_edges()) for ly, G in layers.items()}
    print(f"OASIS multiplex: {len(nodes)} nodes, layers={sizes}")

    report = {"source": "OASIS twitter pilot (gpt-4o-mini, ~111 agents, 4 steps)",
              "n_nodes_union": len(nodes), "layers": {}, "interlayer_S2": {}}

    # per-layer single-layer SFP components (S1=r_deg, S4=beta, S5=lambda2/pc)
    for ly, G in layers.items():
        f = M.single_layer_functionals(G, attr=None, seed=SEED)
        comp = {}
        for func in FUNCS:
            val = f[func]
            z, mu, sd = z_vs_null(G, val, func)
            comp[func] = {"value": float(val) if np.isfinite(val) else None,
                          "null_mean": float(mu) if np.isfinite(mu) else None,
                          "null_sd": float(sd) if np.isfinite(sd) else None,
                          "z_null_sd": float(z) if np.isfinite(z) else None}
        cover = M.detect_communities(G, method="greedy", seed=SEED)
        report["layers"][ly] = {"n": G.number_of_nodes(), "m": G.number_of_edges(),
                                "S1_r_deg": comp["r_deg"], "S4_beta": comp["beta"],
                                "S5_lambda2": comp["lambda2"], "S5_pc": comp["pc"],
                                "n_communities": len(cover)}
        print(f"  {ly:8} n={G.number_of_nodes():3d} m={G.number_of_edges():4d} "
              f"r_deg={comp['r_deg']['value']:+.3f}(z={comp['r_deg']['z_null_sd']:+.2f}) "
              f"beta={comp['beta']['value']:.3f}(z={comp['beta']['z_null_sd']:+.2f}) "
              f"lambda2={comp['lambda2']['value']:.3f}(z={comp['lambda2']['z_null_sd']:+.2f}) "
              f"comm={len(cover)}")

    # inter-layer S2 core: aligned degree correlation rho_12 between each layer pair
    il = M.interlayer_degree_correlation(layers, nodes)
    for pair, d in il.items():
        report["interlayer_S2"][str(pair)] = {k: (float(v) if isinstance(v, (int, float)) and np.isfinite(v) else v)
                                               for k, v in d.items()}
        print(f"  inter-layer {pair}: {d}")

    with open(os.path.join(OUT, "sfp_profile.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {os.path.join(OUT, 'sfp_profile.json')}")


if __name__ == "__main__":
    main()
