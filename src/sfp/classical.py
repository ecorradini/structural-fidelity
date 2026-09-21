"""classical.py -- best non-LLM classical generator reference (README Section 8).

Fits a (degree-corrected) stochastic block model to a single-layer real target
and samples from it, and fits a correlated-multiplex blockmodel (a CMSBM
estimated from a real 2-layer target) and samples from it. These provide the
"as good as a non-LLM model can do" anchor in the sandwich
    null floor < classical-model < LLM-simulators < real-vs-real.

We avoid heavy dependencies (graph-tool): blocks are obtained by community
detection on the target, block connection probabilities are estimated by
counting, and degree correction uses the observed degree sequence.
"""
import numpy as np
import networkx as nx

from . import metrics as M
from . import cmsbm as C


# ---------------------------------------------------------------------------
# Single-layer (degree-corrected) SBM
# ---------------------------------------------------------------------------

def fit_dcsbm(G, n_blocks=None, method="greedy", seed=42):
    """Fit a degree-corrected SBM to G.

    Blocks via community detection (greedy modularity or LPA). Returns a model
    dict: block label per node, block-pair edge counts, block sizes, and the
    observed degree sequence (for degree correction).
    """
    nodes = list(G.nodes())
    cover = M.detect_communities(G, method=method, seed=seed)
    block = {}
    for b, c in enumerate(cover):
        for n in c:
            block[n] = b
    for n in nodes:
        block.setdefault(n, 0)
    B = len(cover) if cover else 1
    # block-pair edge counts
    e_rs = np.zeros((B, B), dtype=float)
    for u, v in G.edges():
        bu, bv = block[u], block[v]
        e_rs[bu, bv] += 1
        if bu != bv:
            e_rs[bv, bu] += 1
        else:
            e_rs[bu, bv] += 1  # count both endpoints for diagonal
    # block sizes and degrees
    sizes = np.zeros(B, dtype=float)
    for n in nodes:
        sizes[block[n]] += 1
    deg = dict(G.degree())
    return {"nodes": nodes, "block": block, "n_blocks": B, "e_rs": e_rs,
            "sizes": sizes, "deg": deg, "seed": seed}


def sample_dcsbm(model, seed=None):
    """Sample a degree-corrected SBM graph from a fitted model.

    Edge prob between u (block r, degree theta_u) and v (block s, theta_v):
        p_uv = min(1, omega_rs * theta_u * theta_v)
    where omega_rs is the block-pair affinity (e_rs normalized by expected
    degree products) -- the standard DCSBM. Degree correction theta is the
    node's observed degree normalized within its block.
    """
    if seed is None:
        seed = model["seed"]
    rng = np.random.RandomState(int(seed))
    nodes = model["nodes"]
    block = model["block"]
    B = model["n_blocks"]
    e_rs = model["e_rs"]
    deg = model["deg"]

    # theta: observed degree / sum of degrees in its block
    block_deg_sum = np.zeros(B, dtype=float)
    for n in nodes:
        block_deg_sum[block[n]] += deg[n]
    theta = {}
    for n in nodes:
        bs = block_deg_sum[block[n]]
        theta[n] = (deg[n] / bs) if bs > 0 else 0.0

    G = nx.Graph()
    G.add_nodes_from(nodes)
    # omega_rs ~ e_rs (already in "stub-pair" counts); use directly as rate
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            r, s = block[u], block[v]
            rate = e_rs[r, s] * theta[u] * theta[v]
            p = 1.0 - np.exp(-rate) if rate > 0 else 0.0
            if rng.rand() < p:
                G.add_edge(u, v)
    # carry the block label as a node attribute
    for n in nodes:
        G.nodes[n]["block"] = int(block[n])
    return G


# ---------------------------------------------------------------------------
# Correlated-multiplex blockmodel fit (estimate CMSBM params from a 2-layer target)
# ---------------------------------------------------------------------------

def fit_correlated_multiplex(layers, nodes, seed=42):
    """Estimate a CMSBM-style model from a real 2-layer multiplex target.

    Returns dict with estimated n, B (2x2 from layer-1 community structure),
    and tau (inter-layer correlation) estimated from rho. Sampling uses
    cmsbm.sample_cmsbm with these parameters.
    """
    names = list(layers.keys())
    assert len(names) >= 2, "need >=2 layers"
    n = len(nodes)
    G1 = layers[names[0]]
    kbar = np.mean([d for _, d in G1.degree()]) if G1.number_of_nodes() else 0.0
    p = float(kbar / max(n - 1, 1))
    # mild assortativity guess from observed degree assortativity sign
    rdeg = M.degree_assortativity(G1)
    c = 0.4 * p if (np.isfinite(rdeg) and rdeg >= 0) else 0.2 * p
    B = np.array([[p + c, p - c], [p - c, p + c]], dtype=float)
    B = np.clip(B, 0.0, 1.0)
    tau_est = C.estimate_tau_from_rho(layers, nodes, B=B, seed=seed)
    return {"n": n, "B": B, "tau": tau_est["tau_hat"],
            "rho_obs": tau_est["rho_obs"], "seed": seed}


def sample_correlated_multiplex(model, seed=None):
    """Sample a 2-layer multiplex from a fitted correlated-multiplex model."""
    if seed is None:
        seed = model["seed"]
    tau = model["tau"]
    if not np.isfinite(tau):
        tau = 0.0
    layers, nodes, latent = C.sample_cmsbm(model["n"], model["B"], float(tau),
                                            seed=int(seed))
    return layers, nodes, latent
