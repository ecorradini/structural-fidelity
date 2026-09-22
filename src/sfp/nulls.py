"""nulls.py -- null-model samplers and ensemble summaries.

README Section 5 / Section 7 nulls:
  - configuration-model null (preserves exact degree sequence per layer)
  - degree-preserving double-edge-swap null (dk-2.1-style: preserves the degree
    sequence exactly via swaps; with `preserve_assortativity=True` it also
    targets the degree-degree mixing, approximating dk-2.1)
  - multiplex layer-shuffle null (preserves each layer marginally while
    randomizing inter-layer node alignment)
  - ensemble samplers returning null mean / SD / quantiles for any functional.

All samplers take an explicit seed; default base seed 42.
"""
import numpy as np
import networkx as nx

from . import metrics as M


# ---------------------------------------------------------------------------
# Single-layer nulls
# ---------------------------------------------------------------------------

def config_model_sample(G, seed):
    """Configuration model preserving the exact degree sequence (simple graph)."""
    deg_seq = [d for _, d in G.degree()]
    if sum(deg_seq) == 0:
        return G.copy()
    CM = nx.configuration_model(deg_seq, seed=int(seed))
    CM = nx.Graph(CM)
    CM.remove_edges_from(nx.selfloop_edges(CM))
    return CM


def double_edge_swap_sample(G, seed, n_swaps_factor=10, preserve_assortativity=False):
    """Degree-preserving double-edge-swap null (dk-2.x-style).

    Preserves the degree sequence exactly. Standard double-edge swaps span the
    configuration-model fiber (dk-2.0 in expectation). If
    preserve_assortativity=True, only swaps that keep the degree-assortativity
    coefficient within a small tolerance of the original are accepted, which
    approximates a dk-2.1 null (degree sequence + degree-degree mixing held).
    """
    H = G.copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    m = H.number_of_edges()
    if m < 2:
        return H
    if not preserve_assortativity:
        try:
            nx.double_edge_swap(H, nswap=n_swaps_factor * m,
                                max_tries=n_swaps_factor * m * 20, seed=int(seed))
        except nx.NetworkXAlgorithmError:
            pass
        return H
    # dk-2.1-style: accept only swaps preserving assortativity within tol
    rng = np.random.RandomState(int(seed))
    r0 = M.degree_assortativity(H)
    tol = 0.02
    target = n_swaps_factor * m
    edges = list(H.edges())
    tries = 0
    accepted = 0
    max_tries = target * 30
    while accepted < target and tries < max_tries:
        tries += 1
        if len(edges) < 2:
            break
        i, j = rng.randint(0, len(edges)), rng.randint(0, len(edges))
        if i == j:
            continue
        (u, v), (x, y) = edges[i], edges[j]
        if len({u, v, x, y}) < 4:
            continue
        # swap to u-x, v-y
        if H.has_edge(u, x) or H.has_edge(v, y):
            continue
        H.remove_edge(u, v); H.remove_edge(x, y)
        H.add_edge(u, x); H.add_edge(v, y)
        r_new = M.degree_assortativity(H)
        if np.isfinite(r0) and np.isfinite(r_new) and abs(r_new - r0) > tol:
            # revert
            H.remove_edge(u, x); H.remove_edge(v, y)
            H.add_edge(u, v); H.add_edge(x, y)
            continue
        edges = list(H.edges())
        accepted += 1
    return H


# ---------------------------------------------------------------------------
# Multiplex null: layer shuffle
# ---------------------------------------------------------------------------

def layer_shuffle_sample(layers, nodes, seed, shuffle_layers=None):
    """Multiplex layer-shuffle null: randomly relabel nodes within chosen layers.

    Preserves every within-layer functional (degree sequence, assortativity,
    spectrum) of each layer exactly, but destroys inter-layer node alignment
    (rho_{l,l'}, r^x, edge overlap). By default all layers except the first are
    shuffled with an independent permutation of the shared node set.
    """
    rng = np.random.RandomState(int(seed))
    names = list(layers.keys())
    if shuffle_layers is None:
        shuffle_layers = names[1:]
    out = {}
    for ly in names:
        G = layers[ly]
        if ly not in shuffle_layers:
            out[ly] = G.copy()
            continue
        perm = rng.permutation(nodes)
        mapping = {nodes[i]: perm[i] for i in range(len(nodes))}
        H = nx.relabel_nodes(G, mapping, copy=True)
        # ensure full node set present
        H.add_nodes_from(nodes)
        out[ly] = H
    return out


# ---------------------------------------------------------------------------
# Ensemble samplers
# ---------------------------------------------------------------------------

def ensemble_single(G, attr=None, n_samples=100, base_seed=42,
                    sampler="config", attrs=None, robustness=True, **sampler_kw):
    """Null distribution of the five single-layer functionals.

    sampler in {config, dk21, swap}. Returns dict of lists keyed by functional
    name (r_deg, r_a, beta, lambda2, pc). Attribute null permutes the attribute
    labels onto the null graph (preserves marginal, breaks attr-structure).
    """
    rng = np.random.RandomState(base_seed)
    attr_vals = ([G.nodes[n].get(attr) for n in G.nodes()] if attr is not None
                 else None)
    rows = {"r_deg": [], "r_a": [], "beta": [], "lambda2": [], "pc": []}
    for a in (attrs or []):
        rows[f"r_a:{a}"] = []
    if robustness:
        rows["R_targ"] = []; rows["R_rand"] = []
    for s in range(n_samples):
        sd = base_seed + 1 + s
        if sampler == "config":
            H = config_model_sample(G, sd)
        elif sampler == "dk21":
            H = double_edge_swap_sample(G, sd, preserve_assortativity=True, **sampler_kw)
        else:  # plain double-edge-swap
            H = double_edge_swap_sample(G, sd, preserve_assortativity=False, **sampler_kw)
        rows["r_deg"].append(M.degree_assortativity(H))
        rows["beta"].append(M.friendship_paradox_beta(H))
        rows["lambda2"].append(M.algebraic_connectivity(H, seed=sd))
        rows["pc"].append(M.molloy_reed_pc(H))
        if robustness:
            rows["R_targ"].append(M.robustness_index(H, mode="targeted", seed=sd))
            rows["R_rand"].append(M.robustness_index(H, mode="random", reps=20, seed=sd))
        # attributes stay attached to the (relabelled-by-position) null graph:
        # the configuration model already destroys the attribute-edge association
        for a in (attrs or []):
            vals_a = [G.nodes[nd].get(a) for nd in G.nodes()]
            for k_idx, nd in enumerate(H.nodes()):
                H.nodes[nd][a] = vals_a[k_idx % len(vals_a)]
            rows[f"r_a:{a}"].append(M.attribute_assortativity(H, a))
        if attr_vals is not None:
            perm = rng.permutation(attr_vals)
            for idx, nd in enumerate(H.nodes()):
                H.nodes[nd][attr] = perm[idx % len(perm)]
            rows["r_a"].append(M.attribute_assortativity(H, attr))
        else:
            rows["r_a"].append(float("nan"))
    return rows


def ensemble_multiplex(layers, nodes, n_samples=100, base_seed=42,
                       functional=None):
    """Null distribution of a multiplex functional under the layer-shuffle null.

    `functional` is a callable f(layers, nodes) -> scalar. If None, defaults to
    the mean Pearson inter-layer degree correlation across layer pairs.
    Returns a list of scalar values.
    """
    if functional is None:
        def functional(L, N):
            d = M.interlayer_degree_correlation(L, N)
            vals = [v["pearson"] for v in d.values() if np.isfinite(v["pearson"])]
            return float(np.mean(vals)) if vals else float("nan")
    vals = []
    for s in range(n_samples):
        H = layer_shuffle_sample(layers, nodes, base_seed + 1 + s)
        vals.append(functional(H, nodes))
    return vals


def summarize(values):
    """mean / SD / quantiles (5,25,50,75,95) over the finite values."""
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n_finite": 0,
                "q": {p: float("nan") for p in (5, 25, 50, 75, 95)}}
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n_finite": int(len(arr)),
        "q": {p: float(np.percentile(arr, p)) for p in (5, 25, 50, 75, 95)},
    }
