"""floor.py -- real-vs-real measurement floor (README Section 8).

Splits a real target into two halves (random node subsample, or a temporal
split if edge timestamps are supplied) and computes the SFP of one half against
the other. This is the irreducible measurement floor a perfect simulator cannot
beat -- the upper anchor of the sandwich
    null floor < classical < LLM-simulators < real-vs-real.

Single-layer and multiplex floors are both provided. The floor is reported as
the standardized divergence D_phi between the two halves, using the null SD of
the FULL target so it is on the same scale as simulator divergences.
"""
import numpy as np
import networkx as nx

from . import metrics as M
from . import nulls as N


# ---------------------------------------------------------------------------
# Splitters
# ---------------------------------------------------------------------------

def random_node_split(nodes, seed=42):
    """Split node set into two disjoint halves."""
    rng = np.random.RandomState(int(seed))
    perm = list(rng.permutation(nodes))
    half = len(perm) // 2
    return perm[:half], perm[half:]


def temporal_edge_split(G, time_attr="time"):
    """Split a graph's edges by median timestamp into early/late subgraphs.

    Requires each edge to carry `time_attr`. Returns (G_early, G_late) on the
    full node set. If no timestamps present, raises ValueError.
    """
    times = [d.get(time_attr) for _, _, d in G.edges(data=True)]
    if any(t is None for t in times) or not times:
        raise ValueError(f"edges lack '{time_attr}' timestamps")
    med = float(np.median(times))
    Ge, Gl = nx.Graph(), nx.Graph()
    Ge.add_nodes_from(G.nodes(data=True)); Gl.add_nodes_from(G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        (Ge if d[time_attr] <= med else Gl).add_edge(u, v)
    return Ge, Gl


# ---------------------------------------------------------------------------
# Single-layer floor
# ---------------------------------------------------------------------------

def real_vs_real_single(G, attr=None, split="node", seed=42,
                        n_null=200, null_sampler="config", attrs=None,
                        null=None):
    """Compute the single-layer real-vs-real floor as D_phi per functional.

    Splits G into two halves (induced subgraphs on a random node bipartition),
    computes each functional on both, and standardizes the gap by the FULL-graph
    null SD. Returns dict {functional: {phiA, phiB, null_sd, D_phi}}.
    """
    if split == "node":
        a, b = random_node_split(list(G.nodes()), seed=seed)
        GA = G.subgraph(a).copy()
        GB = G.subgraph(b).copy()
    else:
        GA, GB = temporal_edge_split(G)

    fA = M.single_layer_functionals(GA, attr=attr, seed=seed, attrs=attrs)
    fB = M.single_layer_functionals(GB, attr=attr, seed=seed, attrs=attrs)
    if null is None:      # a precomputed null ensemble may be passed in
        null = N.ensemble_single(G, attr=attr, n_samples=n_null, base_seed=seed,
                                 sampler=null_sampler, attrs=attrs)
    out = {}
    for key in [k for k in fA if k in null]:
        sd = N.summarize(null[key])["sd"]
        out[key] = {"phiA": fA[key], "phiB": fB[key], "null_sd": sd,
                    "D_phi": M.standardized_divergence(fA[key], fB[key], sd)}
    return out


# ---------------------------------------------------------------------------
# Multiplex floor
# ---------------------------------------------------------------------------

def real_vs_real_multiplex(layers, nodes, seed=42, n_null=200):
    """Multiplex real-vs-real floor: S2 between the two node-half multiplexes.

    Splits the shared node set into halves, induces each layer on each half, and
    computes the aggregate multiplex error S2 between the two half-multiplexes,
    standardized by the layer-shuffle null SD of the Frobenius gap on the full
    target. Returns dict {S2_raw, null_sd, S2_standardized}.
    """
    a, b = random_node_split(nodes, seed=seed)
    layers_a = {ly: layers[ly].subgraph(a).copy() for ly in layers}
    layers_b = {ly: layers[ly].subgraph(b).copy() for ly in layers}

    s2_raw = M.S2_aggregate(layers_a, layers_b, a, b)

    # null SD of the Frobenius gap between full target and its layer-shuffle
    v_full, _ = M.multiplex_profile_vector(layers, nodes)
    gaps = []
    for s in range(n_null):
        H = N.layer_shuffle_sample(layers, nodes, seed + 1 + s)
        v_h, _ = M.multiplex_profile_vector(H, nodes)
        mask = np.isfinite(v_full) & np.isfinite(v_h)
        if np.any(mask):
            gaps.append(float(np.sqrt(np.sum((v_full[mask] - v_h[mask]) ** 2))))
    null_sd = N.summarize(gaps)["sd"]
    s2_std = (s2_raw / null_sd) if (np.isfinite(null_sd) and null_sd > 0
                                    and np.isfinite(s2_raw)) else float("nan")
    return {"S2_raw": s2_raw, "null_sd": null_sd, "S2_standardized": s2_std}
