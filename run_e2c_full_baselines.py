#!/usr/bin/env python3
"""run_e2c_full_baselines.py -- E2/E2b redone (2026-09-22) with
  * S5 split into its two sub-functionals: D_lambda2 (spectral) and D_R
    (Schneider robustness index under targeted attack), replacing the
    degree-only p_c (which is exactly constant along the sweep);
  * ALL structural baselines, not only the degree term: degree-MMD, full IDGG
    and its four terms, clustering-MMD, NetLSD, Portrait divergence, D-measure.
Targets: CS-Aarhus lunch layer (E2) and ASNR macaque grooming layer (E2b).
Outputs: results/sensitivity_full/<target>_sweep.csv + summary.json.
"""
import os, sys, json, csv, datetime
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import data, metrics as M, rewire, baselines as B, nulls as N
import run_e2b_noncanonical as E2B

SEED, N_NULL = 42, 200
RESULTS = os.path.join(HERE, "results", "sensitivity_full"); os.makedirs(RESULTS, exist_ok=True)
FUNCS = ["r_deg", "lambda2", "R_targ", "R_rand", "pc"]


def ladder(G0, seed=SEED):
    m = G0.number_of_edges(); out = []
    for i, fr in enumerate([2.0, 1.0, 0.5, 0.25, 0.10]):
        out.append((f"dis_{fr:g}", fr, rewire.xbs_rewire(G0, "disassortative", n_steps=max(1, int(fr * m)), seed=seed + i, p=1.0)))
    out.append(("original", 0.0, G0.copy()))
    for i, fr in enumerate([0.10, 0.25, 0.5, 1.0, 2.0]):
        out.append((f"asr_{fr:g}", fr, rewire.xbs_rewire(G0, "assortative", n_steps=max(1, int(fr * m)), seed=seed + 100 + i, p=1.0)))
    return out


def sweep(name, G0):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {name}: n={G0.number_of_nodes()} m={G0.number_of_edges()}", flush=True)
    phi0 = M.single_layer_functionals(G0, seed=SEED)
    null = N.ensemble_single(G0, n_samples=N_NULL, base_seed=SEED)
    sd = {k: N.summarize(null[k])["sd"] for k in FUNCS}
    deg0 = sorted(d for _, d in G0.degree())
    rows = []
    for label, frac, Gk in ladder(G0):
        assert sorted(d for _, d in Gk.degree()) == deg0
        phi = M.single_layer_functionals(Gk, seed=SEED)
        base = B.structural_baselines(Gk, G0, seed=SEED)
        row = {"step": label, "rewire_frac": frac, "r_deg": phi["r_deg"], "lambda2": phi["lambda2"],
               "R_targ": phi["R_targ"], "R_rand": phi["R_rand"], "pc": phi["pc"]}
        for k in FUNCS:
            row[f"D_{k}"] = M.standardized_divergence(phi[k], phi0[k], sd[k])
        row.update(base); rows.append(row)
        print(f"  {label:9s} r={phi['r_deg']:+.3f} D_rdeg={row['D_r_deg']:6.2f} D_lam2={row['D_lambda2']:6.2f} D_R={row['D_R_targ']:6.2f} "
              f"D_pc={row['D_pc']:.2f} | degMMD={base['degree_mmd']:+.4f} IDGG={base['idgg']:+.3f} clusMMD={base['clustering_mmd']:+.3f} "
              f"NetLSD={base['netlsd']:.3f} Portrait={base['portrait']:.3f} D-meas={base['dmeasure']:.3f}", flush=True)
    with open(os.path.join(RESULTS, f"{name}_sweep.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    keys = [k for k in rows[0] if k not in ("step", "rewire_frac")]
    summ = {k: {"min": float(np.nanmin([r[k] for r in rows])), "max": float(np.nanmax([r[k] for r in rows]))} for k in keys}
    summ["null_sd"] = sd; summ["n"] = G0.number_of_nodes(); summ["m"] = G0.number_of_edges()
    return summ


def main():
    layers, _ = data.load_aarhus()
    out = {"aarhus_lunch": sweep("aarhus_lunch", layers["lunch"]),
           "asnr_macaque_grooming": sweep("asnr_macaque_grooming", E2B.load_macaque_grooming())}
    with open(os.path.join(RESULTS, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for name, s in out.items():
        print(f"\n{name}: ranges over the 11-step sweep")
        for k in ("D_r_deg", "D_lambda2", "D_R_targ", "D_R_rand", "D_pc", "degree_mmd", "idgg", "idgg_clustering", "idgg_spectrum", "clustering_mmd", "netlsd", "portrait", "dmeasure"):
            print(f"  {k:16s} [{s[k]['min']:+.4f}, {s[k]['max']:+.4f}]  range={s[k]['max'] - s[k]['min']:.4f}")


if __name__ == "__main__":
    main()
