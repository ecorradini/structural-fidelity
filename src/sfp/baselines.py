"""baselines.py -- competitor fidelity metrics (README Section 8).

  - idgg_fidelity_score : GRAPHIA/IDGG-style "Social Fidelity Score" =
        RBF-MMD on degree, clustering, and Laplacian-spectrum distributions,
        plus an edge-overlap term. (Reimplementation; not the original code.)
  - degree_mmd          : plain degree-distribution RBF-MMD (+ KS).
  - control_mmd         : CONTROL metric = MMD on a random, structurally
        -irrelevant node feature (high resolution, no structural meaning;
        README Section 8 H3c).

All MMDs use a Gaussian RBF kernel with the median-distance heuristic
(times BW_FACTOR, a module-level multiplier used only for sensitivity checks).
"""
import numpy as np
import networkx as nx
from scipy import stats


# ---------------------------------------------------------------------------
# RBF-MMD on 1-D samples
# ---------------------------------------------------------------------------

BW_FACTOR = 1.0   # bandwidth multiplier for the median heuristic (1.0 = paper setting)


def rbf_mmd2(x, y, gamma=None):
    """Unbiased squared MMD with Gaussian RBF kernel exp(-d^2/(2 gamma^2))."""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if len(x) == 0 or len(y) == 0:
        return float("nan"), float("nan")
    if gamma is None:
        allv = np.concatenate([x, y]).ravel()
        d = np.abs(allv[:, None] - allv[None, :])
        med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
        gamma = (float(med) if med > 0 else 1.0) * BW_FACTOR

    def kmat(a, b):
        d2 = (a - b.T) ** 2
        return np.exp(-d2 / (2.0 * gamma ** 2))

    Kxx, Kyy, Kxy = kmat(x, x), kmat(y, y), kmat(x, y)
    m, n = len(x), len(y)
    sxx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) if m > 1 else 0.0
    syy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) if n > 1 else 0.0
    sxy = Kxy.sum() / (m * n)
    return float(sxx + syy - 2.0 * sxy), float(gamma)


# ---------------------------------------------------------------------------
# Degree-only baseline
# ---------------------------------------------------------------------------

def degree_mmd(G_sim, G_real):
    """Plain degree-distribution RBF-MMD + 2-sample KS."""
    ds = [d for _, d in G_sim.degree()]
    dr = [d for _, d in G_real.degree()]
    mmd2, gamma = rbf_mmd2(ds, dr)
    ks = stats.ks_2samp(ds, dr) if ds and dr else None
    return {"mmd2": mmd2, "gamma": gamma,
            "ks_stat": float(ks.statistic) if ks else float("nan"),
            "ks_pvalue": float(ks.pvalue) if ks else float("nan")}


# ---------------------------------------------------------------------------
# IDGG-style fidelity score
# ---------------------------------------------------------------------------

def _laplacian_spectrum(G, k=None):
    """Sorted Laplacian eigenvalues of G (giant component, dense)."""
    if G.number_of_nodes() == 0:
        return np.array([])
    GCC = G.subgraph(max(nx.connected_components(G), key=len)).copy() \
        if G.number_of_edges() else G
    if GCC.number_of_nodes() < 2:
        return np.array([0.0])
    L = nx.laplacian_matrix(GCC).toarray().astype(float)
    ev = np.sort(np.linalg.eigvalsh(L))
    return ev


def idgg_fidelity_score(G_sim, G_real, weights=None):
    """IDGG-style Social Fidelity Score (reimplementation, README Section 8).

    Combines:
      - degree MMD
      - clustering-coefficient MMD (per-node local clustering)
      - Laplacian-spectrum MMD (eigenvalue distributions)
      - edge-overlap term (1 - Jaccard) when node identities are shared; else
        density difference as a fallback.
    Lower = more faithful. Returns the components and a weighted aggregate.
    """
    if weights is None:
        weights = {"degree": 0.25, "clustering": 0.25, "spectrum": 0.25, "overlap": 0.25}

    deg = degree_mmd(G_sim, G_real)["mmd2"]

    cs = list(nx.clustering(G_sim).values())
    cr = list(nx.clustering(G_real).values())
    clus, _ = rbf_mmd2(cs, cr)

    ss = _laplacian_spectrum(G_sim)
    sr = _laplacian_spectrum(G_real)
    spec, _ = rbf_mmd2(ss, sr) if len(ss) and len(sr) else (float("nan"), None)

    shared = set(G_sim.nodes()) & set(G_real.nodes())
    if len(shared) >= 2:
        es = set(frozenset(e) for e in G_sim.edges()
                 if e[0] in shared and e[1] in shared)
        er = set(frozenset(e) for e in G_real.edges()
                 if e[0] in shared and e[1] in shared)
        union = len(es | er)
        jac = len(es & er) / union if union else 0.0
        overlap = 1.0 - jac
    else:
        ds = nx.density(G_sim); dr = nx.density(G_real)
        overlap = abs(ds - dr)

    comps = {"degree": deg, "clustering": clus, "spectrum": spec, "overlap": overlap}
    agg = 0.0
    wsum = 0.0
    for k, w in weights.items():
        v = comps.get(k)
        if v is not None and np.isfinite(v):
            agg += w * v
            wsum += w
    score = float(agg / wsum) if wsum > 0 else float("nan")
    return {"components": comps, "score": score, "weights": weights}


# ---------------------------------------------------------------------------
# Control metric: MMD on a random structurally-irrelevant feature
# ---------------------------------------------------------------------------

def control_mmd(G_sim, G_real, seed=42):
    """CONTROL = RBF-MMD on a random node feature independent of structure.

    Draws one i.i.d. N(0,1) feature per node in each graph (no relation to
    topology) and computes the degree-of-freedom-matched MMD. By construction
    this is high-resolution but structurally meaningless (README Section 8,
    H3c control). Returns the MMD and gamma.
    """
    rng = np.random.RandomState(seed)
    fs = rng.normal(size=G_sim.number_of_nodes())
    fr = rng.normal(size=G_real.number_of_nodes())
    mmd2, gamma = rbf_mmd2(fs, fr)
    return {"mmd2": mmd2, "gamma": gamma}


# ---------------------------------------------------------------------------
# Structural graph distances from the graph-comparison literature (added
# 2026-09-22 for the complete-baseline comparison: NetLSD, Portrait
# divergence, D-measure via the reference implementations in `netrd`).
# ---------------------------------------------------------------------------

def _netrd_shim():
    """netrd 0.3.0 calls scipy.errstate (removed from scipy); alias it."""
    import scipy
    if not hasattr(scipy, "errstate"):
        scipy.errstate = np.errstate


def _gcc(G):
    if G.number_of_nodes() == 0 or nx.is_connected(G):
        return G
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def netlsd_distance(G_sim, G_real):
    """NetLSD heat-trace signature distance (Tsitsulin et al. 2018)."""
    _netrd_shim()
    from netrd.distance import NetLSD
    try:
        return float(NetLSD().dist(G_sim, G_real))
    except Exception:
        return float("nan")


def portrait_divergence(G_sim, G_real):
    """Network Portrait Divergence (Bagrow & Bollt 2019)."""
    _netrd_shim()
    from netrd.distance import PortraitDivergence
    try:
        return float(PortraitDivergence().dist(G_sim, G_real))
    except Exception:
        return float("nan")


def d_measure(G_sim, G_real):
    """D-measure (Schieber et al. 2017), computed on the giant components
    because the reference implementation requires connected graphs."""
    _netrd_shim()
    from netrd.distance import DMeasure
    try:
        return float(DMeasure().dist(_gcc(G_sim), _gcc(G_real)))
    except Exception:
        return float("nan")


def clustering_mmd(G_sim, G_real):
    """RBF-MMD^2 (unbiased) between the local clustering-coefficient samples."""
    cs = list(nx.clustering(G_sim).values())
    cr = list(nx.clustering(G_real).values())
    if not cs or not cr:
        return float("nan")
    return float(rbf_mmd2(cs, cr)[0])


def structural_baselines(G_sim, G_real, seed=42):
    """All baselines on one layer pair: degree-MMD, IDGG (full + terms),
    clustering-MMD, NetLSD, Portrait divergence, D-measure, control-MMD."""
    idgg = idgg_fidelity_score(G_sim, G_real)
    return {
        "degree_mmd": degree_mmd(G_sim, G_real)["mmd2"],
        "idgg": idgg["score"],
        "idgg_degree": idgg["components"].get("degree"),
        "idgg_clustering": idgg["components"].get("clustering"),
        "idgg_spectrum": idgg["components"].get("spectrum"),
        "idgg_overlap": idgg["components"].get("overlap"),
        "clustering_mmd": clustering_mmd(G_sim, G_real),
        "netlsd": netlsd_distance(G_sim, G_real),
        "portrait": portrait_divergence(G_sim, G_real),
        "dmeasure": d_measure(G_sim, G_real),
        "control_mmd": control_mmd(G_sim, G_real, seed=seed)["mmd2"],
    }
