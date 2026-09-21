"""Structural-Fidelity Profile (SFP) metrics and configuration-model null.

Implements the exact formulas from SPEC.md Section 3-5:
  - degree assortativity r_deg
  - attribute assortativity r_a
  - friendship-paradox magnitude beta
  - algebraic connectivity lambda_2 (Fiedler value of giant component)
  - Molloy-Reed percolation threshold p_c
  - multiplex: inter-layer degree correlation (Pearson + Spearman), edge overlap (Jaccard)
  - configuration-model null ensemble -> nullMean, nullSD, 95th-percentile threshold
  - standardized divergence D_phi = |phi(sim) - phi(real)| / nullSD(real)

All deterministic given a numpy RandomState. No LLM calls here.
"""
import numpy as np
import networkx as nx
from scipy import stats


# ---------------------------------------------------------------------------
# Single-graph structural functionals
# ---------------------------------------------------------------------------

def degree_assortativity(G):
    if G.number_of_edges() == 0:
        return float("nan")
    try:
        return float(nx.degree_assortativity_coefficient(G))
    except Exception:
        return float("nan")


def attribute_assortativity(G, attr):
    if G.number_of_edges() == 0:
        return float("nan")
    try:
        return float(nx.attribute_assortativity_coefficient(G, attr))
    except Exception:
        return float("nan")


def friendship_paradox_beta(G):
    """beta = mean_i( meandeg(neighbors_i) - deg_i ) / mean_i( deg_i ).

    Inner mean over neighbours; isolated nodes (deg 0) excluded from inner mean
    but their deg (0) still enters the denominator mean_i(deg_i)? SPEC says
    'exclude isolated nodes from the inner mean'. We exclude isolated nodes
    from BOTH the per-node difference term and the denominator, since an
    isolated node has no neighbour mean defined.
    """
    deg = dict(G.degree())
    diffs = []
    degs_used = []
    for i in G.nodes():
        ki = deg[i]
        if ki == 0:
            continue  # isolated: no neighbour-degree mean
        nbr_degs = [deg[j] for j in G.neighbors(i)]
        if len(nbr_degs) == 0:
            continue
        mean_nbr = float(np.mean(nbr_degs))
        diffs.append(mean_nbr - ki)
        degs_used.append(ki)
    if len(degs_used) == 0 or np.mean(degs_used) == 0:
        return float("nan")
    return float(np.mean(diffs) / np.mean(degs_used))


def algebraic_connectivity(G):
    """lambda_2 (Fiedler value) of the giant connected component."""
    if G.number_of_nodes() == 0:
        return float("nan")
    comps = list(nx.connected_components(G))
    if not comps:
        return float("nan")
    gcc_nodes = max(comps, key=len)
    GCC = G.subgraph(gcc_nodes).copy()
    if GCC.number_of_nodes() < 3:
        return float("nan")
    try:
        return float(nx.algebraic_connectivity(GCC, seed=42))
    except Exception:
        # fallback: dense Laplacian eigenvalues
        try:
            L = nx.laplacian_matrix(GCC).toarray().astype(float)
            ev = np.sort(np.linalg.eigvalsh(L))
            return float(ev[1])
        except Exception:
            return float("nan")


def molloy_reed_pc(G):
    """p_c = mean_k / (mean_ksq - mean_k). Guard denominator."""
    degs = np.array([d for _, d in G.degree()], dtype=float)
    if len(degs) == 0:
        return float("nan")
    mean_k = float(np.mean(degs))
    mean_ksq = float(np.mean(degs ** 2))
    denom = mean_ksq - mean_k
    if denom <= 0:
        return float("inf")  # undefined / no percolation threshold
    return float(mean_k / denom)


# ---------------------------------------------------------------------------
# Multiplex functionals (operate on a dict {layer_name: graph} over shared nodes)
# ---------------------------------------------------------------------------

def interlayer_degree_correlation(layers, nodes):
    """Pearson & Spearman correlation of per-node degree between every layer pair."""
    names = list(layers.keys())
    out = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            la, lb = names[a], names[b]
            ka = np.array([layers[la].degree(n) if layers[la].has_node(n) else 0 for n in nodes], dtype=float)
            kb = np.array([layers[lb].degree(n) if layers[lb].has_node(n) else 0 for n in nodes], dtype=float)
            if np.std(ka) == 0 or np.std(kb) == 0:
                pear, spear = float("nan"), float("nan")
            else:
                pear = float(stats.pearsonr(ka, kb)[0])
                spear = float(stats.spearmanr(ka, kb)[0])
            out[f"{la}|{lb}"] = {"pearson": pear, "spearman": spear}
    return out


def edge_overlap_jaccard(layers):
    """Jaccard overlap o = |E_l ∩ E_l'| / |E_l ∪ E_l'| per layer pair (undirected)."""
    names = list(layers.keys())
    out = {}
    edgesets = {n: set(frozenset(e) for e in layers[n].edges()) for n in names}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            la, lb = names[a], names[b]
            inter = len(edgesets[la] & edgesets[lb])
            union = len(edgesets[la] | edgesets[lb])
            out[f"{la}|{lb}"] = float(inter / union) if union > 0 else float("nan")
    return out


# ---------------------------------------------------------------------------
# Configuration-model null
# ---------------------------------------------------------------------------

def config_model_sample(G, seed):
    """Configuration model preserving exact degree sequence, collapsed to simple graph."""
    deg_seq = [d for _, d in G.degree()]
    if sum(deg_seq) == 0:
        return G.copy()
    CM = nx.configuration_model(deg_seq, seed=int(seed))
    CM = nx.Graph(CM)            # collapse parallel edges
    CM.remove_edges_from(nx.selfloop_edges(CM))  # drop self-loops
    return CM


def null_ensemble_single(G, attr, n_samples=200, base_seed=42):
    """Null distribution of the five single-layer functionals over config-model samples.

    Note: configuration model relabels nodes 0..n-1 and loses attributes, so
    attribute assortativity is computed by RANDOMLY PERMUTING the original
    attribute labels onto the null graph (preserves attribute marginal, breaks
    attribute-structure coupling) -- the standard attribute-null.
    """
    attr_vals = [G.nodes[n].get(attr) for n in G.nodes()]
    rng = np.random.RandomState(base_seed)
    rows = {"r_deg": [], "r_a": [], "beta": [], "lambda2": [], "pc": []}
    for s in range(n_samples):
        CM = config_model_sample(G, base_seed + 1 + s)
        rows["r_deg"].append(degree_assortativity(CM))
        rows["beta"].append(friendship_paradox_beta(CM))
        rows["lambda2"].append(algebraic_connectivity(CM))
        rows["pc"].append(molloy_reed_pc(CM))
        # attribute null: permute attribute labels onto CM node set
        perm = rng.permutation(attr_vals)
        nodes_cm = list(CM.nodes())
        for idx, nd in enumerate(nodes_cm):
            CM.nodes[nd][attr] = perm[idx % len(perm)]
        rows["r_a"].append(attribute_assortativity(CM, attr))
    return rows


def summarize_null(values):
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n_finite": 0}
    return {"mean": float(np.mean(arr)), "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "n_finite": int(len(arr))}


def standardized_divergence(phi_sim, phi_real, null_sd):
    if not np.isfinite(phi_sim) or not np.isfinite(phi_real) or not np.isfinite(null_sd) or null_sd == 0:
        return float("nan")
    return float(abs(phi_sim - phi_real) / null_sd)


def threshold_95(null_values, phi_real, null_sd):
    """Empirical 95th percentile of |phi(null) - phi(real)| / null_sd."""
    arr = np.array([v for v in null_values if np.isfinite(v)], dtype=float)
    if len(arr) == 0 or null_sd == 0 or not np.isfinite(null_sd):
        return float("nan")
    stand=np.abs(arr - phi_real) / null_sd
    return float(np.percentile(stand, 95))


# ---------------------------------------------------------------------------
# Degree-only baseline: RBF-MMD + KS
# ---------------------------------------------------------------------------

def rbf_mmd2(x, y, gamma=None):
    """Squared MMD with Gaussian RBF kernel k(a,b)=exp(-||a-b||^2/(2 gamma^2)).

    1-D degree sequences. gamma by median heuristic if None. Returns (mmd2, gamma).
    """
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if gamma is None:
        allv = np.concatenate([x, y]).ravel()
        d = np.abs(allv[:, None] - allv[None, :])
        med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
        gamma = float(med) if med > 0 else 1.0

    def k(a, b):
        d2 = (a[:, None] - b[None, :]) ** 2
        return np.exp(-d2.squeeze(-1) / (2.0 * gamma ** 2)) if d2.ndim == 3 else np.exp(-d2 / (2.0 * gamma ** 2))

    def kmat(a, b):
        d2 = (a - b.T) ** 2
        return np.exp(-d2 / (2.0 * gamma ** 2))

    Kxx = kmat(x, x)
    Kyy = kmat(y, y)
    Kxy = kmat(x, y)
    m, n = len(x), len(y)
    # unbiased within-sample terms
    sum_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) if m > 1 else 0.0
    sum_yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) if n > 1 else 0.0
    sum_xy = Kxy.sum() / (m * n)
    mmd2 = float(sum_xx + sum_yy - 2.0 * sum_xy)
    return mmd2, float(gamma)


def degree_baseline(G_sim, G_real):
    deg_sim = [d for _, d in G_sim.degree()]
    deg_real = [d for _, d in G_real.degree()]
    mmd2, gamma = rbf_mmd2(deg_sim, deg_real)
    ks = stats.ks_2samp(deg_sim, deg_real)
    return {"mmd2": mmd2, "gamma": gamma,
            "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue)}
