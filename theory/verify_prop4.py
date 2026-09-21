"""
Numerical verification of Proposition 4 (multiplex identifiability / degree-blindness
separation) for the planted correlated-multiplex SBM CMSBM(n, B, tau).

This script does NOT prove anything; it numerically corroborates the load-bearing
analytic claims of the appendix proof prop4.tex so that we never ship a formula that
is wrong.

KEY DESIGN POINT (learned from a first, failed attempt). In a *balanced*, symmetric
two-block SBM B=[[a,b],[b,a]] every node has the same expected degree regardless of
its block, so the node DEGREE carries no information about block membership and the
inter-layer DEGREE correlation is ~0 for every tau. To make rho_12 (the S2 statistic)
informative about tau we use a connectivity matrix whose two blocks have DIFFERENT
expected degree -- a "dense" block 0 and a "sparse" block 1 -- so a node's degree
reveals its block. We then keep the per-layer marginal degree DISTRIBUTION identical
across tau by making each node's per-layer block label marginally Uniform{0,1} for
every tau (tau changes only the INTER-layer coupling, never the per-layer marginal).

Model CMSBM(n, B, tau):
  * n even, two equal blocks. Connectivity matrix
        B = [[p, q],
             [q, s]]
    P(i~j | blocks c, c') = B[c, c'].
  * Layer-1 label z1_i: independent Uniform{0,1} per node (NOT assigned by halves --
    independence across nodes is what makes the per-node degrees i.i.d. and lets the
    correlation computation be clean).
  * Layer-2 label: with prob tau copy z2_i = z1_i; else (prob 1-tau) resample z2_i
    ~ Uniform{0,1} independently. => z2_i marginally Uniform{0,1} for EVERY tau, and
    P(z2_i = z1_i) = tau + (1-tau)/2 = (1+tau)/2.

CONSTANT-DEGREE-LAW FIBER. Because z1_i and z2_i are each marginally Uniform{0,1} for
every tau, the per-layer expected degree of a node is the SAME mixture
  E[k^{(l)}] = (n-1) * ( P(block0)*rowsum0 + P(block1)*rowsum1 ) / 1
            = (n-1) * ( (p+q)/2 * 1/2 + (q+s)/2 * 1/2 ),
and more strongly the entire per-layer degree DISTRIBUTION is the identical two-
component mixture for every tau. Hence any degree-only statistic has identical law at
tau_lo and tau_hi.  [Claim (i)]

MONOTONE rho_12(tau). A node's expected layer-l degree conditional on its block is
  mu_0 = (n-1)(p+q)/2   (block 0),   mu_1 = (n-1)(q+s)/2   (block 1).
With block indicator B_i^{(l)} = 1{z_i^{(l)}=1}, the degree is, to leading order in n,
k_i^{(l)} ~ (n-1)[ (1-B_i) (p+q)/2 + B_i (q+s)/2 ] + fluctuation, so the SIGNAL part of
the degree is an affine function of the block indicator. Cov of two Bernoulli(1/2)
indicators with P(equal)=(1+tau)/2 is tau/4, Var=1/4, so corr(B^{(1)},B^{(2)})=tau.
The conditional-mean (between-block) component of the degree variance therefore
correlates across layers with coefficient tau, diluted by the within-block Binomial
edge noise. We verify the resulting rho_12(tau) is strictly increasing and recover
the explicit population formula g(tau) below.

Seed fixed at 42. Raw outputs saved to results/*.json and *.csv.
Refs (bib keys for the appendix): abbe2018community, bickel2009nonparametric.
"""

import json
import os
import csv
import numpy as np

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
RESDIR = os.path.join(HERE, "results")
os.makedirs(RESDIR, exist_ok=True)


def sample_cmsbm(n, B, tau, rng):
    """Sample one CMSBM(n,B,tau); return (k1, k2, z1, z2)."""
    z1 = rng.integers(0, 2, size=n)
    copy_mask = rng.random(n) < tau
    resampled = rng.integers(0, 2, size=n)
    z2 = np.where(copy_mask, z1, resampled)

    def layer_degrees(z):
        P = B[z[:, None], z[None, :]].astype(float)
        np.fill_diagonal(P, 0.0)
        U = rng.random((n, n))
        U = np.triu(U, 1)
        U = U + U.T
        A = (U < P).astype(int)
        np.fill_diagonal(A, 0)
        return A.sum(axis=1)

    return layer_degrees(z1), layer_degrees(z2), z1, z2


def population_rho(n, B, tau):
    """
    Closed-form population inter-layer degree correlation on this fiber.

    Conditional mean degree given block c:  m_c = (n-1) * ( B[c,0]+B[c,1] ) / 2.
    Let d = m_0 - m_1 (between-block degree gap). Block indicator B_i^{(l)}=z_i^{(l)}
    is Bernoulli(1/2). Write k_i^{(l)} = const - d * B_i^{(l)} + eps_i^{(l)} where
    eps is the within-block edge (Binomial) noise, independent across layers given
    blocks, and across nodes.

    Var(k^{(l)}) = d^2 * Var(B) + E[ Var(edge noise | block) ]
                 = d^2/4 + Vbar,
    where Vbar = (1/2) * sum_c (n-1) * pbar_c (1 - pbar_c),  pbar_c = (B[c,0]+B[c,1])/2
    is the mean within-row connection prob for block c (variance of a sum of (n-1)
    independent Bernoulli edges with the per-row average success prob; we use the
    average-prob approximation, exact in the leading 1/n term).

    Cov(k^{(1)}, k^{(2)}) = d^2 * Cov(B^{(1)}, B^{(2)}) = d^2 * tau/4
    (edge noises independent across layers => contribute 0).

    => rho_12(tau) = (d^2 * tau/4) / (d^2/4 + Vbar) = tau / (1 + 4 Vbar / d^2) = c * tau,
       with c = 1 / (1 + 4 Vbar / d^2) in (0,1), strictly increasing and linear in tau.
    """
    rowsum = (B[:, 0] + B[:, 1]) / 2.0          # mean within-row prob per block
    m = (n - 1) * rowsum                          # conditional mean degree per block
    d = m[0] - m[1]
    Vbar = 0.5 * sum((n - 1) * pc * (1 - pc) for pc in rowsum)
    c = 1.0 / (1.0 + 4.0 * Vbar / (d * d))
    return c * tau, c


def main():
    rng = np.random.default_rng(SEED)

    # B = [[p,q],[q,s]] with DIFFERENT block degrees: dense block 0, sparse block 1.
    p, q, s = 0.50, 0.10, 0.10
    B = np.array([[p, q], [q, s]])
    # marginal per-pair edge prob, averaged over the Uniform{0,1}^2 block draw:
    #   = (1/4)(p + q + q + s) = (p + 2q + s)/4   -- tau-FREE.
    marg_pair_prob = (p + 2 * q + s) / 4.0

    out = {
        "seed": SEED,
        "model": "CMSBM(n,B,tau), B=[[p,q],[q,s]], 2 layers, per-node Uniform{0,1} blocks",
        "B": B.tolist(),
        "marg_pair_edge_prob_tau_free": marg_pair_prob,
        "refs": ["abbe2018community", "bickel2009nonparametric"],
    }

    # =====================================================================
    # CLAIM (A): per-layer degree DISTRIBUTION identical across tau.
    # Strong check: compare the full empirical per-layer degree distribution
    # (pooled over instances) at tau_lo vs tau_hi via a two-sample KS distance,
    # plus equality of mean marginal pair prob.
    # =====================================================================
    from scipy.stats import ks_2samp
    n_marg = 400
    tau_lo, tau_hi = 0.0, 0.8
    reps = 200
    degs = {tau_lo: [], tau_hi: []}
    pair_prob = {tau_lo: 0.0, tau_hi: 0.0}
    for tau in (tau_lo, tau_hi):
        cnt = 0
        for _ in range(reps):
            k1, k2, _, _ = sample_cmsbm(n_marg, B, tau, rng)
            degs[tau].append(k1); degs[tau].append(k2)
            pair_prob[tau] += (k1.sum() + k2.sum()) / (2.0 * n_marg * (n_marg - 1))
            cnt += 1
        pair_prob[tau] /= cnt
        degs[tau] = np.concatenate(degs[tau])
    ks_stat, ks_p = ks_2samp(degs[tau_lo], degs[tau_hi])
    out["claim_A_constant_degree_law"] = {
        "tau_lo": tau_lo, "tau_hi": tau_hi,
        "theoretical_marg_pair_prob": marg_pair_prob,
        "empirical_marg_pair_prob_tau_lo": pair_prob[tau_lo],
        "empirical_marg_pair_prob_tau_hi": pair_prob[tau_hi],
        "degree_law_KS_distance_lo_vs_hi": float(ks_stat),
        "degree_law_KS_pvalue": float(ks_p),
        "mean_degree_tau_lo": float(degs[tau_lo].mean()),
        "mean_degree_tau_hi": float(degs[tau_hi].mean()),
        "sd_degree_tau_lo": float(degs[tau_lo].std()),
        "sd_degree_tau_hi": float(degs[tau_hi].std()),
        "note": "tiny KS distance + matching means/sds => per-layer degree law is tau-free",
    }

    # =====================================================================
    # CLAIM (B): rho_12(tau) = c*tau, strictly increasing; matches population_rho.
    # =====================================================================
    n_rho = 4000
    taus = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    n_inst = 30
    g0, c_const = population_rho(n_rho, B, 0.0)  # get c
    rho_rows = []
    for tau in taus:
        g_theory, _ = population_rho(n_rho, B, tau)
        rhos = []
        for _ in range(n_inst):
            k1, k2, _, _ = sample_cmsbm(n_rho, B, tau, rng)
            rhos.append(np.corrcoef(k1, k2)[0, 1])
        rhos = np.array(rhos)
        rho_rows.append({
            "tau": tau, "g_of_tau_theory": float(g_theory),
            "rho_hat_mean": float(rhos.mean()), "rho_hat_sd": float(rhos.std(ddof=1)),
            "n": n_rho, "n_instances": n_inst,
        })
    out["claim_B_monotone_rho"] = {
        "g_of_tau": "rho_12(tau) = c * tau",
        "c_constant": float(c_const),
        "grid": rho_rows,
        "strictly_increasing": all(
            rho_rows[i]["rho_hat_mean"] < rho_rows[i + 1]["rho_hat_mean"]
            for i in range(len(rho_rows) - 1)),
        "max_abs_theory_minus_empirical": max(
            abs(r["g_of_tau_theory"] - r["rho_hat_mean"]) for r in rho_rows),
    }

    # =====================================================================
    # CLAIM (ii) RATE: sd(rho_hat) ~ C * n^{-1/2}; loglog slope ~ -0.5.
    # =====================================================================
    tau_rate = 0.5
    ns = [250, 500, 1000, 2000, 4000, 8000]
    reps_rate = 80
    rate_rows = []
    for n in ns:
        rhos = [np.corrcoef(*sample_cmsbm(n, B, tau_rate, rng)[:2])[0, 1]
                for _ in range(reps_rate)]
        rhos = np.array(rhos)
        rate_rows.append({"n": n, "rho_hat_mean": float(rhos.mean()),
                          "rho_hat_sd": float(rhos.std(ddof=1))})
    logn = np.log([r["n"] for r in rate_rows])
    logsd = np.log([r["rho_hat_sd"] for r in rate_rows])
    slope, intercept = np.polyfit(logn, logsd, 1)
    out["claim_ii_rate"] = {
        "tau": tau_rate, "grid": rate_rows,
        "loglog_slope_sd_vs_n": float(slope), "expected_slope": -0.5,
        "note": "slope ~ -0.5 confirms O_P(n^{-1/2}) concentration of rho_hat",
    }

    with open(os.path.join(RESDIR, "prop4_verification.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(RESDIR, "prop4_rho_grid.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "g_of_tau_theory", "rho_hat_mean", "rho_hat_sd", "n", "n_instances"])
        for r in rho_rows:
            w.writerow([r["tau"], r["g_of_tau_theory"], r["rho_hat_mean"],
                        r["rho_hat_sd"], r["n"], r["n_instances"]])

    print("== CLAIM (A) constant per-layer degree LAW ==")
    cA = out["claim_A_constant_degree_law"]
    print(f"  marg pair prob: theory={marg_pair_prob:.4f} "
          f"lo={cA['empirical_marg_pair_prob_tau_lo']:.4f} hi={cA['empirical_marg_pair_prob_tau_hi']:.4f}")
    print(f"  mean degree lo={cA['mean_degree_tau_lo']:.3f} hi={cA['mean_degree_tau_hi']:.3f}")
    print(f"  sd degree   lo={cA['sd_degree_tau_lo']:.3f} hi={cA['sd_degree_tau_hi']:.3f}")
    print(f"  KS distance(lo,hi)={cA['degree_law_KS_distance_lo_vs_hi']:.4f} (p={cA['degree_law_KS_pvalue']:.3f})")
    print(f"== CLAIM (B) rho(tau)=c*tau, c={c_const:.4f} ==")
    for r in rho_rows:
        print(f"  tau={r['tau']:.1f}  g(tau)={r['g_of_tau_theory']:.4f}  "
              f"rho_hat={r['rho_hat_mean']:.4f} +/- {r['rho_hat_sd']:.4f}")
    print(f"  strictly increasing: {out['claim_B_monotone_rho']['strictly_increasing']}")
    print(f"  max|theory-emp| = {out['claim_B_monotone_rho']['max_abs_theory_minus_empirical']:.4f}")
    print(f"== CLAIM (ii) rate ==  loglog slope = {slope:.3f} (expected -0.5)")
    print(f"\nSaved: {os.path.join(RESDIR, 'prop4_verification.json')}")


if __name__ == "__main__":
    main()
