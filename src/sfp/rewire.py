"""rewire.py -- targeted degree-preserving rewiring (Xulvi-Brunet & Sokolov).

Sweeps the degree-assortativity coefficient while EXACTLY preserving the degree
sequence, so it can build witness pairs (README Observation 2) and assortativity
ladders for sensitivity tests.

Algorithm (Xulvi-Brunet & Sokolov 2004): pick two edges (e1,e2) at random; order
their four endpoints by degree. With probability p, reconnect so the two
highest-degree nodes link and the two lowest link (assortative); otherwise link
highest-with-lowest (disassortative). Reject moves creating multi-/self-edges.
Degree sequence is invariant under every accepted move.
"""
import numpy as np
import networkx as nx

from . import metrics as M


def xbs_rewire(G, target="assortative", n_steps=None, seed=42, p=1.0):
    """Xulvi-Brunet-Sokolov rewiring toward an assortativity target.

    target in {"assortative", "disassortative"}. p is the probability of taking
    the target-consistent reconnection on each accepted step (p=1 => maximal
    push). Returns a NEW graph with the identical degree sequence.
    """
    H = G.copy()
    H.remove_edges_from(nx.selfloop_edges(H))
    rng = np.random.RandomState(int(seed))
    m = H.number_of_edges()
    if m < 2:
        return H
    if n_steps is None:
        n_steps = 10 * m
    assort = (target == "assortative")
    edges = list(H.edges())
    accepted = 0
    tries = 0
    max_tries = n_steps * 20
    while accepted < n_steps and tries < max_tries:
        tries += 1
        i, j = rng.randint(0, len(edges)), rng.randint(0, len(edges))
        if i == j:
            continue
        (a, b), (c, d) = edges[i], edges[j]
        quad = [a, b, c, d]
        if len(set(quad)) < 4:
            continue
        degs = {x: H.degree(x) for x in quad}
        ordered = sorted(quad, key=lambda x: degs[x])  # ascending degree
        lo1, lo2, hi1, hi2 = ordered[0], ordered[1], ordered[2], ordered[3]
        use_target = rng.rand() < p
        if (assort and use_target) or (not assort and not use_target):
            # assortative wiring: (lo1-lo2), (hi1-hi2)
            ne1, ne2 = (lo1, lo2), (hi1, hi2)
        else:
            # disassortative wiring: (lo1-hi2),(lo2-hi1)
            ne1, ne2 = (lo1, hi2), (lo2, hi1)
        # reject self/multi edges
        if ne1[0] == ne1[1] or ne2[0] == ne2[1]:
            continue
        if H.has_edge(*ne1) or H.has_edge(*ne2):
            continue
        # original edges still present?
        if not (H.has_edge(a, b) and H.has_edge(c, d)):
            continue
        H.remove_edge(a, b); H.remove_edge(c, d)
        H.add_edge(*ne1); H.add_edge(*ne2)
        edges = list(H.edges())
        accepted += 1
    return H


def assortativity_ladder(G, levels=5, seed=42):
    """Build a ladder of graphs spanning disassortative -> assortative.

    Returns a list of (label, graph, r_deg) with the original degree sequence
    preserved throughout. Endpoints are maximally pushed; the middle is the
    original. Useful for the witness-family / sweep experiments.
    """
    out = []
    # disassortative end
    Gd = xbs_rewire(G, "disassortative", seed=seed)
    out.append(("disassortative", Gd, M.degree_assortativity(Gd)))
    # original
    out.append(("original", G.copy(), M.degree_assortativity(G)))
    # assortative end
    Ga = xbs_rewire(G, "assortative", seed=seed + 1)
    out.append(("assortative", Ga, M.degree_assortativity(Ga)))
    return out
