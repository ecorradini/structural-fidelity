#!/usr/bin/env python3
"""
E4 of the paper (script name kept from the first numbering): the SFP applied to
a native OASIS output.

Reads the per-layer edge lists exported by sims/oasis/extract_multiplex.py
(follow, repost, quote, like; user ids of the OASIS database) and reports the
SFP structural fingerprint of the multiplex: every functional with its
position, in null standard deviations, relative to a degree-preserving
configuration-model null (single-layer functionals) or to the layer-shuffle
null (inter-layer coupling). No platform-matched real reference exists, so
there is no real-vs-real floor and no verdict: this is the fingerprint the SFP
returns on a system we did not build, at the scale of the run.

Single-layer functionals, on the active nodes of each layer: r_deg (S1),
r_a on the agents' topical focus (S1; generated profiles only), beta (S4),
lambda_2 of the giant component and the robustness index R (S5), greedy
modularity Q (the community structure S3 compares). Inter-layer: aligned
degree correlation rho_12 and edge-overlap Jaccard for every layer pair (S2).

Usage: run_e5_oasis.py [--edges DIR] [--profiles CSV] [--label NAME] [--n-null 200]
Output: results/oasis/sfp_profile_<label>.json
"""
import os, sys, json, time, argparse
import numpy as np
import networkx as nx
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import metrics as M, nulls as N  # noqa: E402

M.DENSE_LAMBDA2_MAX = 3000          # exact dense eigensolver at this size (networkx's TraceMIN can stall)
LAYERS = ["follow", "repost", "quote", "like"]
SEED = 42
MIN_EDGES = 50                      # a layer with fewer edges is reported but not profiled


def load_layer(path):
    G = nx.Graph()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                u, v = line.split()
                G.add_edge(int(u), int(v))
    return G


def focus_assortativity(G, focus):
    H = G.subgraph([n for n in G.nodes() if isinstance(focus.get(n), str) and focus.get(n)]).copy()
    if H.number_of_edges() < 3:
        return float("nan")
    nx.set_node_attributes(H, {n: focus[n] for n in H.nodes()}, "focus")
    try:
        return float(nx.attribute_assortativity_coefficient(H, "focus"))
    except Exception:
        return float("nan")


def modularity(G):
    if G.number_of_edges() == 0:
        return float("nan"), 0
    cover = M.detect_communities(G, method="greedy", seed=SEED)
    return float(nx.community.modularity(G, cover)), len(cover)


def functionals(G, focus):
    Q, ncom = modularity(G)
    return {"r_deg": M.degree_assortativity(G), "r_focus": focus_assortativity(G, focus),
            "beta": M.friendship_paradox_beta(G), "lambda2": M.algebraic_connectivity(G, seed=SEED),
            "R_targ": M.robustness_index(G, "targeted"), "Q": Q, "n_communities": ncom}


def z(value, draws):
    d = np.array([x for x in draws if x is not None and np.isfinite(x)], float)
    if len(d) < 3 or not np.isfinite(value) or d.std() == 0:
        return float("nan"), float("nan"), float("nan")
    return float((value - d.mean()) / d.std()), float(d.mean()), float(d.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=os.path.join(HERE, "sims", "oasis", "results", "edges"))
    ap.add_argument("--profiles", default="")
    ap.add_argument("--label", default="pilot")
    ap.add_argument("--n-null", type=int, default=200)
    args = ap.parse_args()
    out_dir = os.path.join(HERE, "results", "oasis"); os.makedirs(out_dir, exist_ok=True)
    focus = {}
    if args.profiles:
        df = pd.read_csv(args.profiles, index_col=0)
        # OASIS user ids equal the agent ids, i.e. the 0-based rows of the profile file (column user_id)
        focus = {int(i): (f if isinstance(f, str) and f else None) for i, f in zip(df["user_id"], df.get("focus", pd.Series([None] * len(df))))}
    layers = {ly: load_layer(os.path.join(args.edges, f"{ly}.edges")) for ly in LAYERS}
    rep_small = {ly: G.number_of_edges() for ly, G in layers.items() if G.number_of_edges() < MIN_EDGES}
    layers = {ly: G for ly, G in layers.items() if G.number_of_edges() >= MIN_EDGES}
    nodes = sorted(set().union(*[set(G.nodes()) for G in layers.values()]))
    t0 = time.time()
    rep = {"label": args.label, "edges_dir": args.edges, "n_null": args.n_null, "n_nodes_union": len(nodes),
           "layers": {}, "interlayer": {}, "layers_too_small": rep_small}
    for ly, G in layers.items():
        f = functionals(G, focus)
        null = {k: [] for k in f}
        for s in range(args.n_null):
            H = N.config_model_sample(G, SEED + 1 + s)
            fh = functionals(H, focus)
            for k in f:
                null[k].append(fh[k])
        degs = np.array([d for _, d in G.degree()], float)
        entry = {"n_active": G.number_of_nodes(), "m": G.number_of_edges(), "mean_degree": float(degs.mean()),
                 "max_degree": int(degs.max()), "n_communities": f["n_communities"]}
        for k in ("r_deg", "r_focus", "beta", "lambda2", "R_targ", "Q"):
            zz, mu, sd = z(f[k], null[k])
            entry[k] = {"value": f[k], "null_mean": mu, "null_sd": sd, "z": zz}
        rep["layers"][ly] = entry
        print(f"{ly:7s} n={entry['n_active']:4d} m={entry['m']:5d} <k>={entry['mean_degree']:.2f} kmax={entry['max_degree']:3d} | "
              + " ".join(f"{k}={entry[k]['value']:+.3f}(z={entry[k]['z']:+.1f})" for k in ("r_deg", "r_focus", "beta", "lambda2", "R_targ", "Q")),
              flush=True)
    rho = M.interlayer_degree_correlation(layers, nodes); ov = M.edge_overlap_jaccard(layers)
    null_rho, null_ov = {k: [] for k in rho}, {k: [] for k in ov}
    for s in range(args.n_null):
        Hs = N.layer_shuffle_sample(layers, nodes, SEED + 1 + s)
        r_s = M.interlayer_degree_correlation(Hs, nodes); o_s = M.edge_overlap_jaccard(Hs)
        for k in rho:
            null_rho[k].append(r_s[k]["pearson"])
        for k in ov:
            null_ov[k].append(o_s.get(k, float("nan")))
    for k in rho:
        zr, mr, sr = z(rho[k]["pearson"], null_rho[k]); zo, mo, so = z(ov.get(k, float("nan")), null_ov.get(k, []))
        rep["interlayer"][str(k)] = {"rho": rho[k]["pearson"], "rho_z": zr, "rho_null_mean": mr,
                                     "jaccard": ov.get(k), "jaccard_z": zo, "jaccard_null_mean": mo}
        print(f"  {str(k):28s} rho={rho[k]['pearson']:+.3f} (z={zr:+.1f})  jaccard={ov.get(k, float('nan')):.3f} (z={zo:+.1f})", flush=True)
    rep["secs"] = round(time.time() - t0, 1)
    out = os.path.join(out_dir, f"sfp_profile_{args.label}.json")
    with open(out, "w") as fh:
        json.dump(rep, fh, indent=1, default=float)
    print(f"wrote {out} ({rep['secs']} s)")


if __name__ == "__main__":
    main()
