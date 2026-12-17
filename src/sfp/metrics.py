"""metrics.py -- the five SFP components, standardized divergence, FAIL thresholds.

Definitions follow README.md Sections 5-8 (Definition 1-3).

Single-layer functionals
  - degree_assortativity        r_deg   (S1)
  - attribute_assortativity     r_a     (S1)
  - friendship_paradox_beta     beta    (S4)
  - algebraic_connectivity      lambda_2(S5)
  - molloy_reed_pc              p_c     (S5)

Multiplex functionals (operate on a dict {layer_name: nx.Graph} over a shared
node set)
  - interlayer_degree_correlation   rho_{l,l'}   (Pearson + Spearman)
  - cross_layer_assortativity       r^x_{l,l'}
  - edge_overlap_jaccard            o_{l,l'}     (Jaccard)
  - S2_aggregate                    aggregate multiplex error S2 (Frobenius gap)

Community
  - detect_communities              greedy_modularity / asyn_lpa
  - community_overlap_S3            S3 = 0.5*[(1-NMI)+(1-overlap)] vs reference cover

Calibration / thresholding
  - standardized_divergence D_phi = |phi(sim) - phi(real)| / null_sd(real)
  - empirical_quantile_threshold    95th-pct FAIL threshold per component

This module performs NO randomness of its own except where a seed is passed
through to networkx (e.g. algebraic_connectivity). No LLM calls.
"""
import numpy as np
import networkx as nx
from scipy import stats

try:
    from sklearn.metrics import normalized_mutual_info_score
except Exception:  # pragma: no cover
    normalized_mutual_info_score = None


# ===========================================================================
# Single-layer structural functionals
# ===========================================================================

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
    """beta = mean_i(meandeg(N_i) - k_i) / mean_i(k_i), isolated nodes excluded.

    The friendship-paradox magnitude (README Definition 2, S4). Isolated nodes
    (k_i == 0) have no neighbour-degree mean and are dropped from both the
    numerator difference term and the denominator.
    """
    deg = dict(G.degree())
    diffs, degs_used = [], []
    for i in G.nodes():
        ki = deg[i]
        if ki == 0:
            continue
        nbr_degs = [deg[j] for j in G.neighbors(i)]
        if not nbr_degs:
            continue
        diffs.append(float(np.mean(nbr_degs)) - ki)
        degs_used.append(ki)
    if not degs_used or np.mean(degs_used) == 0:
        return float("nan")
    return float(np.mean(diffs) / np.mean(degs_used))


DENSE_LAMBDA2_MAX = 500   # exact dense eigensolver up to this component size


def algebraic_connectivity(G, seed=42):
    """lambda_2 (Fiedler value) of the giant connected component.

    Components up to DENSE_LAMBDA2_MAX nodes use the dense symmetric eigensolver:
    networkx's default TraceMIN-PCG has no iteration cap in its inner CG loop and
    can stall indefinitely on small graphs (seen on simulated Lazega layers). On
    140 test graphs both agree to 1e-12 relative; larger graphs keep networkx.
    """
    if G.number_of_nodes() == 0:
        return float("nan")
    comps = list(nx.connected_components(G))
    if not comps:
        return float("nan")
    GCC = G.subgraph(max(comps, key=len)).copy()
    if GCC.number_of_nodes() < 3:
        return float("nan")
    if GCC.number_of_nodes() <= DENSE_LAMBDA2_MAX:
        L = nx.laplacian_matrix(GCC).toarray().astype(float)
        return float(np.sort(np.linalg.eigvalsh(L))[1])
    try:
        return float(nx.algebraic_connectivity(GCC, seed=seed))
    except Exception:
        try:
            L = nx.laplacian_matrix(GCC).toarray().astype(float)
            ev = np.sort(np.linalg.eigvalsh(L))
            return float(ev[1])
        except Exception:
            return float("nan")


def molloy_reed_pc(G):
    """Molloy-Reed percolation threshold p_c = <k> / (<k^2> - <k>)."""
    degs = np.array([d for _, d in G.degree()], dtype=float)
    if len(degs) == 0:
        return float("nan")
    mean_k = float(np.mean(degs))
    denom = float(np.mean(degs ** 2)) - mean_k
    if denom <= 0:
        return float("inf")
    return float(mean_k / denom)


# ===========================================================================
# Multiplex functionals
# ===========================================================================

def robustness_index(G, mode="targeted", reps=20, seed=42):
    """Schneider et al. (2011, PNAS 108:3838) robustness index

        R = (1/N) * sum_{Q=1}^{N} s(Q),

    where s(Q) is the fraction of nodes in the largest connected component
    after removing Q nodes. mode="targeted": recalculated-degree attack (at
    each step remove the node of currently highest degree; ties by node
    order); mode="random": random failure, averaged over `reps` orders.
    Computed in O((n+m) log n) by determining the removal order forward and
    replaying it backwards with a union-find (Newman--Ziff style), so it stays
    usable at n = 1e4-1e5. Unlike the Molloy--Reed p_c, R depends on structure
    beyond the degree sequence (assortativity, modularity), so it is not
    invariant under degree-preserving rewiring.
    """
    import heapq
    n = G.number_of_nodes()
    if n < 2:
        return float("nan")
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    adj = [[idx[u] for u in G.neighbors(v) if u != v] for v in nodes]

    def replay(order):
        parent = list(range(n)); size = [1] * n; present = [False] * n
        largest = 0; acc = 0.0

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        # state after removing Q = n-1, ..., 1 nodes: present set = order[Q:]
        for q in range(n - 1, 0, -1):
            v = order[q]; present[v] = True; rv = find(v)
            for u in adj[v]:
                if present[u]:
                    ru = find(u)
                    if ru != rv:
                        if size[ru] < size[rv]:
                            ru, rv = rv, ru
                        parent[rv] = ru; size[ru] += size[rv]; rv = ru
            if size[rv] > largest:
                largest = size[rv]
            acc += largest / n
        return acc / n          # Q = n contributes s(N) = 0

    if mode == "targeted":
        deg = [len(a) for a in adj]
        heap = [(-deg[i], i) for i in range(n)]; heapq.heapify(heap)
        removed = [False] * n; order = []
        while heap:
            d, i = heapq.heappop(heap)
            if removed[i] or -d != deg[i]:
                continue            # stale entry
            removed[i] = True; order.append(i)
            for u in adj[i]:
                if not removed[u]:
                    deg[u] -= 1
                    heapq.heappush(heap, (-deg[u], u))
        return float(replay(order))
    rng = np.random.RandomState(int(seed))
    vals = [replay(list(rng.permutation(n))) for _ in range(int(reps))]
    return float(np.mean(vals))


def _node_degree_vector(layers, nodes):
    names = list(layers.keys())
    K = np.zeros((len(nodes), len(names)), dtype=float)
    for c, ly in enumerate(names):
        G = layers[ly]
        for r, n in enumerate(nodes):
            K[r, c] = G.degree(n) if G.has_node(n) else 0
    return names, K


def interlayer_degree_correlation(layers, nodes):
    """Pearson & Spearman correlation of per-node degree for every layer pair.

    rho_{l,l'} (README Definition 2, S2). Alignment-free.
    """
    names, K = _node_degree_vector(layers, nodes)
    out = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ka, kb = K[:, a], K[:, b]
            if np.std(ka) == 0 or np.std(kb) == 0:
                pear = spear = float("nan")
            else:
                pear = float(stats.pearsonr(ka, kb)[0])
                spear = float(stats.spearmanr(ka, kb)[0])
            out[f"{names[a]}|{names[b]}"] = {"pearson": pear, "spearman": spear}
    return out


def cross_layer_assortativity(layers, nodes):
    """Cross-layer assortativity r^x_{l,l'} (README Definition 2, S2).

    Pearson correlation of (k^{l}_u, k^{l'}_v) over the edges of a *reference*
    union graph: for each unordered pair {l, l'} we take the union of the two
    layers' edge sets and, for each edge {u,v}, form the two ordered degree
    pairs (k^l_u, k^{l'}_v) and (k^l_v, k^{l'}_u). The Pearson correlation of
    these stacked pairs is the cross-layer degree mixing coefficient. Alignment
    -free in the sense that it needs only the shared node identities within a
    single simulated/real multiplex, not a cross-network node match.
    """
    names = list(layers.keys())
    out = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            la, lb = names[a], names[b]
            Ga, Gb = layers[la], layers[lb]
            dega = dict(Ga.degree())
            degb = dict(Gb.degree())
            union = set(frozenset(e) for e in Ga.edges()) | set(
                frozenset(e) for e in Gb.edges())
            xs, ys = [], []
            for e in union:
                e = tuple(e)
                if len(e) != 2:
                    continue
                u, v = e
                xs.append(dega.get(u, 0)); ys.append(degb.get(v, 0))
                xs.append(dega.get(v, 0)); ys.append(degb.get(u, 0))
            if len(xs) < 2 or np.std(xs) == 0 or np.std(ys) == 0:
                out[f"{la}|{lb}"] = float("nan")
            else:
                out[f"{la}|{lb}"] = float(stats.pearsonr(xs, ys)[0])
    return out


def edge_overlap_jaccard(layers):
    """Jaccard edge overlap o_{l,l'} = |E_l & E_l'| / |E_l | E_l'| per pair."""
    names = list(layers.keys())
    es = {n: set(frozenset(e) for e in layers[n].edges()) for n in names}
    out = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            la, lb = names[a], names[b]
            inter = len(es[la] & es[lb])
            union = len(es[la] | es[lb])
            out[f"{la}|{lb}"] = float(inter / union) if union > 0 else float("nan")
    return out


def multiplex_profile_vector(layers, nodes):
    """Stack the alignment-free multiplex quantities Pi(G) into a flat vector.

    Pi(G) = { rho_{l,l'} (pearson), r^x_{l,l'}, o_{l,l'} } over all layer pairs,
    in a deterministic pair order. Returns (vector, labels).
    """
    rho = interlayer_degree_correlation(layers, nodes)
    rx = cross_layer_assortativity(layers, nodes)
    ov = edge_overlap_jaccard(layers)
    vec, labels = [], []
    for key in sorted(rho.keys()):
        vec.append(rho[key]["pearson"]); labels.append(f"rho:{key}")
        vec.append(rx.get(key, float("nan"))); labels.append(f"rx:{key}")
        vec.append(ov.get(key, float("nan"))); labels.append(f"o:{key}")
    return np.array(vec, dtype=float), labels


def S2_aggregate(layers_sim, layers_real, nodes_sim, nodes_real, null_sd=None):
    """Aggregate multiplex error S2 = Frobenius gap of the Pi vectors.

    S2 = ||Pi(sim) - Pi(real)||_F, optionally standardized by a layer-shuffle
    null SD of that Frobenius gap (pass null_sd to get the standardized D_Pi).
    NaN entries are dropped pairwise. Requires the two multiplexes to share the
    same layer-pair labelling (same layer names).
    """
    v_sim, lab_sim = multiplex_profile_vector(layers_sim, nodes_sim)
    v_real, lab_real = multiplex_profile_vector(layers_real, nodes_real)
    if lab_sim != lab_real:
        # align by common labels
        common = [l for l in lab_sim if l in lab_real]
        idx_s = [lab_sim.index(l) for l in common]
        idx_r = [lab_real.index(l) for l in common]
        v_sim, v_real = v_sim[idx_s], v_real[idx_r]
    mask = np.isfinite(v_sim) & np.isfinite(v_real)
    if not np.any(mask):
        return float("nan")
    frob = float(np.sqrt(np.sum((v_sim[mask] - v_real[mask]) ** 2)))
    if null_sd is not None and np.isfinite(null_sd) and null_sd > 0:
        return frob / null_sd
    return frob


# ===========================================================================
# Community overlap (S3)
# ===========================================================================

def detect_communities(G, method="greedy", seed=42):
    """Return a list of node-sets. method in {greedy, lpa, louvain}."""
    if G.number_of_edges() == 0:
        return [set(G.nodes())] if G.number_of_nodes() else []
    if method == "lpa":
        comms = nx.algorithms.community.asyn_lpa_communities(G, seed=seed)
        return [set(c) for c in comms]
    if method == "louvain":
        comms = nx.algorithms.community.louvain_communities(G, seed=seed)
        return [set(c) for c in comms]
    comms = nx.algorithms.community.greedy_modularity_communities(G)
    return [set(c) for c in comms]


def _cover_to_labels(cover, nodes):
    """Map a list of node-sets to a label per node (first-membership wins)."""
    lab = {n: -1 for n in nodes}
    for k, c in enumerate(cover):
        for n in c:
            if n in lab and lab[n] == -1:
                lab[n] = k
    return [lab[n] for n in nodes]


def _rand_index(cover_a, cover_b, nodes):
    """Plain Rand index (fraction of concordant node pairs). Kept for
    reference only: it is what earlier runs reported under the name "omega"."""
    la = np.array(_cover_to_labels(cover_a, nodes))
    lb = np.array(_cover_to_labels(cover_b, nodes))
    n = len(nodes)
    if n < 2:
        return float("nan")
    agree = 0; total = 0
    for i in range(n):
        for j in range(i + 1, n):
            agree += int((la[i] == la[j]) == (lb[i] == lb[j])); total += 1
    return float(agree / total) if total else float("nan")


def _omega_index(cover_a, cover_b, nodes):
    """Omega index of Collins & Dent (1988) for two covers on a shared node
    set. For non-overlapping covers (partitions, the case produced by
    detect_communities) it coincides with the adjusted Rand index, which is
    what is computed here (chance-corrected: 0 for random agreement, 1 for
    identical partitions)."""
    try:
        from sklearn.metrics import adjusted_rand_score
    except Exception:
        return float("nan")
    la = _cover_to_labels(cover_a, nodes)
    lb = _cover_to_labels(cover_b, nodes)
    if len(nodes) < 2:
        return float("nan")
    return float(adjusted_rand_score(lb, la))


def community_overlap_S3(G, reference_cover, nodes, method="greedy", seed=42):
    """S3 = 0.5*[(1 - NMI) + (1 - Omega)] vs a fixed reference cover.

    Alignment-dependent (README Definition 2/Definition 0): valid on the
    seeded-topology probe where node identity is inherited. Detects communities
    on G then compares to reference_cover over the shared `nodes`.
    Returns dict with nmi, omega, S3.
    """
    detected = detect_communities(G, method=method, seed=seed)
    la = _cover_to_labels(detected, nodes)
    lb = _cover_to_labels(reference_cover, nodes)
    if normalized_mutual_info_score is None:
        nmi = float("nan")
    else:
        nmi = float(normalized_mutual_info_score(lb, la))
    omega = _omega_index(detected, reference_cover, nodes)
    if np.isfinite(nmi) and np.isfinite(omega):
        s3 = 0.5 * ((1 - nmi) + (1 - omega))
    else:
        s3 = float("nan")
    return {"nmi": nmi, "omega": omega, "S3": s3}


# ===========================================================================
# Standardized divergence + per-component FAIL thresholds (Definition 1)
# ===========================================================================

def standardized_divergence(phi_sim, phi_real, null_sd):
    """D_phi = |phi(sim) - phi(real)| / null_sd(real)."""
    if not (np.isfinite(phi_sim) and np.isfinite(phi_real)
            and np.isfinite(null_sd)) or null_sd == 0:
        return float("nan")
    return float(abs(phi_sim - phi_real) / null_sd)


def empirical_quantile_threshold(null_values, phi_real, null_sd, q=95):
    """Per-component FAIL threshold t_phi (README Definition 1).

    t_phi = empirical q-th percentile of |phi(N) - phi(real)| / null_sd under
    the null ensemble. For Gaussian-null components (r_deg, r_a) this is ~2 by
    coincidence; for lambda_2, p_c, NMI, Omega it is read off the empirical
    quantile (non-Gaussian).
    """
    arr = np.array([v for v in null_values if np.isfinite(v)], dtype=float)
    if len(arr) == 0 or not np.isfinite(null_sd) or null_sd == 0:
        return float("nan")
    stand = np.abs(arr - phi_real) / null_sd
    return float(np.percentile(stand, q))


def component_pass_fail(D_phi, t_phi):
    """PASS = D_phi < t_phi (README Definition 3). Returns True=PASS."""
    if not (np.isfinite(D_phi) and np.isfinite(t_phi)):
        return None
    return bool(D_phi < t_phi)


# ===========================================================================
# Convenience: compute the single-layer SFP component scalars on a graph
# ===========================================================================

def single_layer_functionals(G, attr=None, seed=42, attrs=None, robustness=True):
    """Return the single-layer functionals as a dict.

    Keys: r_deg, beta, lambda2, pc, r_a (for `attr`), and, when `attrs` (a list
    of categorical node-attribute names) is given, one "r_a:<name>" per
    attribute. When `robustness` is True also R_targ / R_rand, the Schneider
    et al. (2011) robustness index under recalculated-degree attack and under
    random failure (replaces the degree-only p_c inside S5).
    """
    out = {
        "r_deg": degree_assortativity(G),
        "beta": friendship_paradox_beta(G),
        "lambda2": algebraic_connectivity(G, seed=seed),
        "pc": molloy_reed_pc(G),
    }
    out["r_a"] = attribute_assortativity(G, attr) if attr is not None else float("nan")
    for a in (attrs or []):
        out[f"r_a:{a}"] = attribute_assortativity(G, a)
    if robustness:
        out["R_targ"] = robustness_index(G, mode="targeted", seed=seed)
        out["R_rand"] = robustness_index(G, mode="random", reps=20, seed=seed)
    return out
