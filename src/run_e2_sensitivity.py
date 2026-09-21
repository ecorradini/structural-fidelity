"""run_e2_sensitivity.py -- Experiment E2 (Paper A): degree-blind witness / sensitivity.

Claim under test (README Observation 2): degree-based fidelity metrics (degree-MMD,
the degree term of an IDGG-style score) are BLIND to structural changes that exactly
preserve the degree sequence, whereas the SFP components S1 (degree assortativity) and
S5 (spectral / algebraic connectivity) detect them and grow monotonically.

Procedure
---------
1. Take a real single-layer network: the CS-Aarhus `lunch` layer (61 nodes, 193 edges,
   r_deg ~ 0). It is the reference graph G0.
2. Build an assortativity ladder by Xulvi-Brunet-Sokolov targeted degree-preserving
   double-edge swaps (rewire.xbs_rewire). A monotone sequence of rewiring intensities
   drives the degree-assortativity coefficient from strongly disassortative, through the
   original value, to strongly assortative -- while EXACTLY preserving the degree
   sequence of G0 at every step (asserted in code).
3. At each step k, compare the rewired graph G_k against the reference G0 and record:
     - degree_mmd2          : RBF-MMD on the degree distribution  (expected ~ 0)
     - idgg_degree_term     : the degree-MMD component of the IDGG-style score (~ 0)
     - idgg_score           : full IDGG-style Social Fidelity Score (clustering+spectrum
                              terms can move; degree term stays ~0)
     - S1 = D_phi(r_deg)    : SFP component S1 = standardized divergence of degree
                              assortativity, |r_deg(G_k)-r_deg(G0)| / null_sd
     - S5 = D_phi(lambda2)  : SFP component S5 (spectral) = standardized divergence of
                              algebraic connectivity, |lambda2(G_k)-lambda2(G0)| / null_sd
   The null SDs are the configuration-model null SDs computed ONCE on G0.
4. Quantify: max degree-MMD over the sweep vs max Delta-S1 (and the S1/S5 ranges).

Outputs (all under experiments/results/sensitivity and experiments/figures):
  results/sensitivity/sweep.csv      one row per ladder step
  results/sensitivity/summary.json   headline numbers + provenance
  figures/sensitivity_sweep.pdf      degree metrics flat near 0 vs SFP growing

No LLM. Fixed seed 42. Every number comes from executed code; nothing is invented.
"""
import os
import csv
import json
import datetime
import numpy as np
import networkx as nx

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sfp import data, metrics as M, rewire, baselines, nulls

SEED = 42
N_NULL = 200            # config-model null ensemble size for S1/S5 standardization
LAYER = "lunch"         # CS-Aarhus single layer used as the real reference graph

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, "..", "results", "sensitivity"))
FIGURES = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)


def degree_sequence(G):
    return tuple(sorted(d for _, d in G.degree()))


def build_ladder(G0, seed=SEED):
    """Monotone assortativity ladder, all sharing G0's exact degree sequence.

    Disassortative end (decreasing intensity) -> original -> assortative end
    (increasing intensity). Each step is an independent XBS rewiring of G0 at a
    fixed intensity (fraction of |E| accepted swaps), so the steps are
    reproducible and ordered by assortativity target.
    """
    m = G0.number_of_edges()
    # rewiring intensities as fractions of |E|; larger fraction => stronger push
    dis_fracs = [2.0, 1.0, 0.5, 0.25, 0.10]     # strong -> weak disassortative
    asr_fracs = [0.10, 0.25, 0.5, 1.0, 2.0]     # weak -> strong assortative
    ladder = []
    for i, fr in enumerate(dis_fracs):
        ns = max(1, int(fr * m))
        H = rewire.xbs_rewire(G0, "disassortative", n_steps=ns, seed=seed + i, p=1.0)
        ladder.append((f"dis_{fr:g}", "disassortative", fr, ns, H))
    ladder.append(("original", "original", 0.0, 0, G0.copy()))
    for i, fr in enumerate(asr_fracs):
        ns = max(1, int(fr * m))
        H = rewire.xbs_rewire(G0, "assortative", n_steps=ns, seed=seed + 100 + i, p=1.0)
        ladder.append((f"asr_{fr:g}", "assortative", fr, ns, H))
    return ladder


def main():
    log = []
    def L(msg):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}")
        log.append(msg)

    np.random.seed(SEED)

    # ---- 1. real reference graph -------------------------------------------
    layers, nodes = data.load_aarhus()
    G0 = layers[LAYER]
    G0.remove_edges_from(nx.selfloop_edges(G0))
    deg0 = degree_sequence(G0)
    r_deg0 = M.degree_assortativity(G0)
    lam2_0 = M.algebraic_connectivity(G0, seed=SEED)
    # degree-MMD of G0 against itself: the value any degree-preserving graph must
    # return (identical degree multiset). The unbiased MMD^2 estimator gives a
    # small constant (here slightly negative) for identical distributions.
    degmmd_self = baselines.degree_mmd(G0, G0)["mmd2"]
    L(f"reference = CS-Aarhus '{LAYER}' layer: n={G0.number_of_nodes()} "
      f"m={G0.number_of_edges()} r_deg={r_deg0:.4f} lambda2={lam2_0:.4f}")
    L(f"degree-MMD^2(G0,G0) = {degmmd_self:.6e} (constant any degree-preserving "
      f"graph must reproduce)")

    # ---- 2. config-model null SDs on G0 (for S1/S5 standardization) ---------
    null = nulls.ensemble_single(G0, attr=None, n_samples=N_NULL,
                                 base_seed=SEED, sampler="config")
    sd_rdeg = nulls.summarize(null["r_deg"])["sd"]
    sd_lam2 = nulls.summarize(null["lambda2"])["sd"]
    L(f"config-model null SD: r_deg={sd_rdeg:.5f} lambda2={sd_lam2:.5f} "
      f"(n_null={N_NULL})")

    # ---- 3. ladder sweep ----------------------------------------------------
    ladder = build_ladder(G0, seed=SEED)
    rows = []
    for label, direction, frac, n_steps, Gk in ladder:
        assert degree_sequence(Gk) == deg0, (
            f"degree sequence NOT preserved at step {label}")
        r_deg_k = M.degree_assortativity(Gk)
        lam2_k = M.algebraic_connectivity(Gk, seed=SEED)

        dmmd = baselines.degree_mmd(Gk, G0)              # G_sim=Gk vs G_real=G0
        idgg = baselines.idgg_fidelity_score(Gk, G0)

        S1 = M.standardized_divergence(r_deg_k, r_deg0, sd_rdeg)
        S5 = M.standardized_divergence(lam2_k, lam2_0, sd_lam2)

        row = {
            "label": label,
            "direction": direction,
            "rewire_frac": frac,
            "n_swaps": n_steps,
            "deg_preserved": True,
            "r_deg": r_deg_k,
            "delta_r_deg": r_deg_k - r_deg0,
            "lambda2": lam2_k,
            "delta_lambda2": lam2_k - lam2_0,
            "degree_mmd2": dmmd["mmd2"],
            "degree_ks_stat": dmmd["ks_stat"],
            "idgg_degree_term": idgg["components"]["degree"],
            "idgg_clustering_term": idgg["components"]["clustering"],
            "idgg_spectrum_term": idgg["components"]["spectrum"],
            "idgg_overlap_term": idgg["components"]["overlap"],
            "idgg_score": idgg["score"],
            "S1_assortativity": S1,
            "S5_spectral": S5,
        }
        rows.append(row)
        L(f"{label:>10s} r_deg={r_deg_k:+.4f} | degMMD={dmmd['mmd2']:.2e} "
          f"idgg_deg={idgg['components']['degree']:.2e} idgg={idgg['score']:.4f} "
          f"| S1={S1:.3f} S5={S5:.3f}")

    # order rows by r_deg so the sweep is monotone in assortativity for plotting
    rows_sorted = sorted(rows, key=lambda r: r["r_deg"])

    # ---- 4. headline quantification ----------------------------------------
    def finite(vals):
        return [v for v in vals if v is not None and np.isfinite(v)]

    degmmd_vals = finite([r["degree_mmd2"] for r in rows])
    idgg_deg_vals = finite([r["idgg_degree_term"] for r in rows])
    S1_vals = finite([r["S1_assortativity"] for r in rows])
    S5_vals = finite([r["S5_spectral"] for r in rows])
    rdeg_vals = finite([r["r_deg"] for r in rows])

    max_degmmd = max(degmmd_vals)
    max_idgg_deg = max(idgg_deg_vals)
    max_S1 = max(S1_vals)
    max_S5 = max(S5_vals)
    # max deviation of the degree metrics from their G0-vs-G0 self-comparison value:
    # this is the cleanest statement of degree-blindness (it is ~0 to machine eps).
    max_abs_dev_degmmd = max(abs(v - degmmd_self) for v in degmmd_vals)
    max_abs_dev_idgg_deg = max(abs(v - degmmd_self) for v in idgg_deg_vals)

    summary = {
        "experiment": "E2_sensitivity_degree_blind_witness",
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "reference_graph": {
            "dataset": "CS-Aarhus", "layer": LAYER,
            "n_nodes": G0.number_of_nodes(), "n_edges": G0.number_of_edges(),
            "r_deg": r_deg0, "lambda2": lam2_0,
            "degree_sequence_sum": int(sum(deg0)),
        },
        "rewiring": {
            "method": "Xulvi-Brunet & Sokolov targeted degree-preserving "
                      "double-edge swaps (rewire.xbs_rewire, p=1.0)",
            "degree_sequence_exactly_preserved_all_steps": all(
                r["deg_preserved"] for r in rows),
            "n_steps": len(rows),
        },
        "null_standardization": {
            "sampler": "configuration_model",
            "n_null": N_NULL,
            "sd_r_deg": sd_rdeg,
            "sd_lambda2": sd_lam2,
        },
        "ranges": {
            "r_deg_min": min(rdeg_vals),
            "r_deg_max": max(rdeg_vals),
            "r_deg_span": max(rdeg_vals) - min(rdeg_vals),
            "S1_assortativity_min": min(S1_vals),
            "S1_assortativity_max": max_S1,
            "S5_spectral_min": min(S5_vals),
            "S5_spectral_max": max_S5,
        },
        "headline": {
            "degree_mmd2_self_comparison": degmmd_self,
            "degree_mmd2_constant_over_sweep": bool(
                max(degmmd_vals) - min(degmmd_vals) < 1e-9),
            "max_abs_deviation_degree_mmd2_from_self": max_abs_dev_degmmd,
            "max_abs_deviation_idgg_degree_term_from_self": max_abs_dev_idgg_deg,
            "max_degree_mmd2": max_degmmd,
            "max_idgg_degree_term": max_idgg_deg,
            "max_delta_S1": max_S1,
            "max_delta_S5": max_S5,
        },
        "interpretation": (
            "Degree sequence is preserved exactly at every step, so degree-MMD and "
            "the IDGG degree term stay at floating-point noise (~0) across the whole "
            "assortativity sweep, while SFP S1 (assortativity) and S5 (spectral) grow "
            "to many null-SDs. Degree-based metrics are blind to this structural change; "
            "SFP is not."
        ),
    }

    # ---- 5. write CSV -------------------------------------------------------
    csv_path = os.path.join(RESULTS, "sweep.csv")
    fieldnames = list(rows_sorted[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_sorted:
            w.writerow(r)
    L(f"wrote {csv_path}")

    json_path = os.path.join(RESULTS, "summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    L(f"wrote {json_path}")

    # ---- 6. figure ----------------------------------------------------------
    rdeg = [r["r_deg"] for r in rows_sorted]
    degmmd = [r["degree_mmd2"] for r in rows_sorted]
    idgg_deg = [r["idgg_degree_term"] for r in rows_sorted]
    S1 = [r["S1_assortativity"] for r in rows_sorted]
    S5 = [r["S5_spectral"] for r in rows_sorted]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(rdeg, S1, "o-", color="#1f77b4", lw=2, ms=5,
            label=r"SFP $S_1$ (assortativity) $D_\phi$")
    ax.plot(rdeg, S5, "s-", color="#9467bd", lw=2, ms=5,
            label=r"SFP $S_5$ (spectral) $D_\phi$")
    ax.plot(rdeg, degmmd, "^--", color="#d62728", lw=1.6, ms=5,
            label="degree-MMD$^2$ (degree-blind)")
    ax.plot(rdeg, idgg_deg, "v--", color="#ff7f0e", lw=1.6, ms=5,
            label="IDGG degree term (degree-blind)")
    ax.axvline(r_deg0, color="grey", ls=":", lw=1)
    ax.annotate("original", xy=(r_deg0, 0), xytext=(r_deg0 + 0.02, max(S1) * 0.85),
                fontsize=8, color="grey")
    ax.set_xlabel(r"degree assortativity $r_{\mathrm{deg}}$ after rewiring "
                  r"(degree sequence fixed)")
    ax.set_ylabel("metric value")
    ax.set_title("E2: degree-blind metrics stay ~0 while SFP grows\n"
                 f"(CS-Aarhus '{LAYER}' layer, exact degree-preserving XBS swaps)")
    ax.legend(loc="upper center", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(FIGURES, "sensitivity_sweep.pdf")
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    L(f"wrote {fig_path}")

    # console headline
    L("=" * 60)
    L(f"degree-MMD^2 constant over sweep = {degmmd_self:.6e} "
      f"(max abs dev from self = {max_abs_dev_degmmd:.2e})")
    L(f"max degree-MMD^2 over sweep = {max_degmmd:.3e}")
    L(f"max IDGG degree term        = {max_idgg_deg:.3e}")
    L(f"S1 range = [{min(S1_vals):.3f}, {max_S1:.3f}]")
    L(f"S5 range = [{min(S5_vals):.3f}, {max_S5:.3f}]")
    L(f"r_deg range = [{min(rdeg_vals):.3f}, {max(rdeg_vals):.3f}]")

    with open(os.path.join(RESULTS, "run_log.txt"), "w") as f:
        f.write("\n".join(log))

    return summary


if __name__ == "__main__":
    main()
