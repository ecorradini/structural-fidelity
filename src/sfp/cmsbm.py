"""cmsbm.py -- Correlated-Multiplex Stochastic Block Model (README Prop. 4).

CMSBM(n, B, tau): L=2 layers on n nodes, K=2 blocks.
  - Each node has a latent block in each layer. Layer-1 block z1_i ~ Uniform{0,1}.
  - Layer-2 block z2_i = z1_i with probability (1+tau)/2, flipped with prob
    (1-tau)/2  (tau in [-1,1] is the inter-layer block correlation; tau=1 =>
    perfectly aligned communities, tau=0 => independent).
  - Within each layer, edges are Bernoulli with prob B[z_u, z_v] (block-
    assortative connectivity matrix B, 2x2, symmetric).

KEY PROPERTY (constant expected degree, independent of tau): because block
labels are marginally Uniform{0,1} in BOTH layers for every tau, the expected
degree of any node in either layer is
        E[k] = (n-1) * 0.5 * (B[0,0]+B[0,1])      (row-sum-balanced B)
which does NOT depend on tau when B has equal row sums (B[0,0]+B[0,1] ==
B[1,0]+B[1,1]). The helper `constant_degree_tau_pair` builds an explicit B with
this property so a (tau_lo, tau_hi) pair has identical expected degree law while
inter-layer correlation differs by Omega(1) -- the Le Cam two-point witness.

tau is recovered from the observed inter-layer degree correlation rho via
`estimate_tau_from_rho` (monotone calibration); a direct block-overlap estimator
`estimate_tau_from_blocks` is also provided when latent labels are known.
"""
import numpy as np
import networkx as nx

from . import metrics as M


def _row_balanced(B):
    B = np.asarray(B, dtype=float)
    return abs((B[0, 0] + B[0, 1]) - (B[1, 0] + B[1, 1])) < 1e-9


def sample_cmsbm(n, B, tau, seed=42, attr_name="block"):
    """Sample a CMSBM. Returns (layers dict, nodes list, latent dict).

    layers = {"layer1": G1, "layer2": G2} over shared nodes 0..n-1, with node
    attribute `attr_name` set to the layer-1 block label. latent holds z1, z2.
    """
    B = np.asarray(B, dtype=float)
    rng = np.random.RandomState(int(seed))
    nodes = list(range(n))
    z1 = rng.randint(0, 2, size=n)
    keep = rng.rand(n) < (1.0 + tau) / 2.0
    z2 = np.where(keep, z1, 1 - z1)

    def build(z):
        G = nx.Graph()
        G.add_nodes_from(nodes)
        # upper-triangular Bernoulli draws, vectorised (boolean mask, no Python
        # per-pair loop -- this is the difference between seconds and minutes at
        # n in the thousands).
        iu, ju = np.triu_indices(n, k=1)
        p = B[z[iu], z[ju]]
        draws = rng.rand(len(iu)) < p
        src = iu[draws].tolist()
        dst = ju[draws].tolist()
        G.add_edges_from(zip(src, dst))
        return G

    G1, G2 = build(z1), build(z2)
    for i in nodes:
        G1.nodes[i][attr_name] = int(z1[i])
        G2.nodes[i][attr_name] = int(z2[i])
    layers = {"layer1": G1, "layer2": G2}
    latent = {"z1": z1.tolist(), "z2": z2.tolist()}
    return layers, nodes, latent


def expected_degree(n, B):
    """Expected per-node degree in either layer (marginal Uniform{0,1} blocks).

    E[k] = (n-1) * 0.5 * mean over the node's own block of (B[block, .] avg).
    With marginally uniform blocks: E[k] = (n-1) * 0.25 * (sum of all 4 B
    entries). Independent of tau by construction.
    """
    B = np.asarray(B, dtype=float)
    return float((n - 1) * 0.25 * B.sum())


def constant_degree_tau_pair(n, base_p=0.10, contrast=0.06, tau_lo=0.0, tau_hi=0.8):
    """Build (B, tau_lo, tau_hi) so the expected degree law is identical.

    B is row-balanced block-assortative:
        B = [[base_p+contrast, base_p-contrast],
             [base_p-contrast, base_p+contrast]]
    Row sums are equal (= 2*base_p), so expected degree is constant in tau. The
    two tau values give Omega(1) different inter-layer correlation but identical
    degree distribution -- the README Prop. 4 Le Cam two-point construction.
    Returns dict with B, tau_lo, tau_hi, expected_degree.
    """
    B = np.array([[base_p + contrast, base_p - contrast],
                  [base_p - contrast, base_p + contrast]], dtype=float)
    assert _row_balanced(B)
    return {"B": B, "tau_lo": float(tau_lo), "tau_hi": float(tau_hi),
            "expected_degree": expected_degree(n, B)}


def estimate_tau_from_blocks(latent):
    """tau-hat from known latent labels: 2*P(z1==z2) - 1."""
    z1 = np.asarray(latent["z1"]); z2 = np.asarray(latent["z2"])
    if len(z1) == 0:
        return float("nan")
    p_same = float(np.mean(z1 == z2))
    return float(2.0 * p_same - 1.0)


def estimate_tau_from_rho(layers, nodes, B=None, n_calib=9, n_per=3,
                          n_nodes_calib=None, seed=42):
    """Estimate tau from the observed inter-layer degree correlation rho.

    Builds a monotone calibration curve tau -> E[rho] by simulating CMSBM at a
    grid of tau values (with the supplied or inferred B) and inverting it onto
    the observed rho of `layers`. Returns dict {tau_hat, rho_obs, curve}.
    """
    rho_obs = _mean_interlayer_rho(layers, nodes)
    n = len(nodes) if n_nodes_calib is None else n_nodes_calib
    if B is None:
        # crude B from observed mean degree, assume mild assortativity
        kbar = np.mean([d for _, d in layers[list(layers)[0]].degree()])
        p = float(kbar / max(n - 1, 1))
        c = 0.4 * p
        B = np.array([[p + c, p - c], [p - c, p + c]], dtype=float)
    taus = np.linspace(-0.9, 0.9, n_calib)
    curve = []
    for ti, t in enumerate(taus):
        vals = []
        for r in range(n_per):
            L, N, _ = sample_cmsbm(n, B, float(t), seed=seed + 100 * ti + r)
            vals.append(_mean_interlayer_rho(L, N))
        curve.append((float(t), float(np.nanmean(vals))))
    xs = np.array([c[1] for c in curve])
    ts = np.array([c[0] for c in curve])
    order = np.argsort(xs)
    xs, ts = xs[order], ts[order]
    if not np.isfinite(rho_obs) or np.all(~np.isfinite(xs)):
        tau_hat = float("nan")
    else:
        tau_hat = float(np.interp(rho_obs, xs, ts))
    return {"tau_hat": tau_hat, "rho_obs": rho_obs, "curve": curve}


def _mean_interlayer_rho(layers, nodes):
    d = M.interlayer_degree_correlation(layers, nodes)
    vals = [v["pearson"] for v in d.values() if np.isfinite(v["pearson"])]
    return float(np.mean(vals)) if vals else float("nan")
