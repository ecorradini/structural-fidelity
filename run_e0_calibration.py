"""Experiment E0 -- calibration + interpretation floors for Paper A.

No LLM. Fixed seed 42. Two public multiplex datasets: CS-Aarhus + Lazega.

Five SFP components:
  S1  single-layer assortativity        (r_deg, and r_a when attributes exist)
  S2  multiplex inter-layer structure   (Frobenius gap of the Pi vector)
  S3  community overlap                  (NMI/Omega vs reference cover)
  S4  friendship-paradox magnitude       (beta)
  S5  percolation / spectral             (lambda2, p_c)

Null sampler per component (as appropriate):
  S1, S4, S5 : single-layer null on the chosen single-layer target
               (config model + dk-2.1 double-edge-swap as a robustness check)
  S2         : multiplex layer-shuffle null
  S3         : single-layer config-model null on the chosen target

(a) PER-COMPONENT NULL CALIBRATION
    Draw >=500 null samples per component. Set the 95th-percentile FAIL
    threshold on a calibration split and MEASURE the held-out false-FAIL rate
    (target [0.02, 0.08]). To avoid the trivial circularity of testing the
    threshold on the same samples used to set it, we split the null ensemble
    50/50 into calibration (threshold) and test (measured exceedance) halves.

(b) REAL-VS-REAL FLOOR
    Split each real target into halves (random node subsample; temporal if
    timestamps exist -- none do here) and compute SFP(half||half) repeatedly
    over many seeds, recording the floor distribution per component.

(c) CLASSICAL ANCHOR
    Fit the classical DCSBM (single-layer components) and correlated-multiplex
    blockmodel (S2) to each real target and compute its SFP vs real.

SANDWICH per component: null-floor < classical < real-vs-real.
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
sys.path.insert(0, SRC)

import sfp.data as D
import sfp.metrics as M
import sfp.nulls as N
import sfp.floor as F
import sfp.classical as CL

SEED = 42
N_NULL = 600          # >= 500 null samples per component
N_FLOOR = 100         # real-vs-real repetitions (over seeds)
RESULTS = os.path.join(HERE, "results", "calibration_v2")
os.makedirs(RESULTS, exist_ok=True)

# Single-layer functional components and which null functional reads them
SINGLE_COMPONENTS = {
    "S1": "r_deg",     # single-layer assortativity
    "S4": "beta",      # friendship paradox
    "S5": "lambda2",   # spectral sub-functional of S5
    "S5_R": "R_targ",  # robustness sub-functional of S5 (Schneider index, targeted attack; replaces p_c)
}


def jdump(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)
    print(f"  wrote {path}")
    return path


def finite(xs):
    return np.array([float(v) for v in xs if np.isfinite(v)], dtype=float)


# ---------------------------------------------------------------------------
# Dataset wiring
# ---------------------------------------------------------------------------

def load_datasets():
    """Return {name: {layers, nodes, target_layer, attr}} for >=2 multiplexes."""
    dsets = {}

    la, na = D.load_aarhus()
    dsets["aarhus"] = {
        "layers": la, "nodes": na,
        "target_layer": "work",   # densest social layer
        "attr": None,             # no usable node attributes
    }

    ll, nl, attrs = D.load_lazega()
    dsets["lazega"] = {
        "layers": ll, "nodes": nl,
        "target_layer": "co-work",  # densest layer
        "attr": "practice",         # 2-value attribute -> r_a defined
    }
    return dsets


# ---------------------------------------------------------------------------
# (a) PER-COMPONENT NULL CALIBRATION + measured false-FAIL rate
# ---------------------------------------------------------------------------

def single_layer_null_values(G, functional_key, attr, n_samples, sampler):
    """Null distribution of one single-layer functional under `sampler`."""
    rows = N.ensemble_single(G, attr=attr, n_samples=n_samples,
                             base_seed=SEED, sampler=sampler)
    return rows[functional_key]


def measure_false_fail(null_vals, phi_real, null_sd, q=95, seed=SEED):
    """Split-half calibration: set t_phi at q-pct on the calibration half,
    measure the fraction of the test half whose standardized divergence
    exceeds t_phi (the held-out false-FAIL rate).

    Returns dict with threshold, false_fail_rate, n_cal, n_test, n_fail.
    """
    arr = finite(null_vals)
    if len(arr) < 20 or not np.isfinite(null_sd) or null_sd == 0:
        return {"threshold": float("nan"), "false_fail_rate": float("nan"),
                "n_cal": 0, "n_test": 0, "n_fail": 0,
                "threshold_full": float("nan")}
    rng = np.random.RandomState(int(seed))
    idx = rng.permutation(len(arr))
    half = len(arr) // 2
    cal = arr[idx[:half]]
    test = arr[idx[half:]]
    # standardized divergence of each null sample vs the real value
    s_cal = np.abs(cal - phi_real) / null_sd
    s_test = np.abs(test - phi_real) / null_sd
    t_phi = float(np.percentile(s_cal, q))
    n_fail = int(np.sum(s_test > t_phi))
    ffr = float(n_fail / len(s_test)) if len(s_test) else float("nan")
    # also the threshold computed on the full ensemble (paper-reported t_phi)
    s_full = np.abs(arr - phi_real) / null_sd
    t_full = float(np.percentile(s_full, q))
    return {"threshold": t_phi, "false_fail_rate": ffr,
            "n_cal": int(len(cal)), "n_test": int(len(s_test)),
            "n_fail": n_fail, "threshold_full": t_full}


def calibrate_dataset(name, ds):
    """Per-component false-FAIL calibration for one dataset."""
    layers, nodes = ds["layers"], ds["nodes"]
    G = layers[ds["target_layer"]]
    attr = ds["attr"]
    print(f"[{name}] target single-layer = '{ds['target_layer']}' "
          f"(n={G.number_of_nodes()}, m={G.number_of_edges()})")

    out = {"dataset": name, "target_layer": ds["target_layer"],
           "n_null": N_NULL, "components": {}}

    # ---- S1 (r_deg), S4 (beta), S5 (lambda2) via config-model null ----
    cfg_rows = N.ensemble_single(G, attr=attr, n_samples=N_NULL,
                                 base_seed=SEED, sampler="config")
    real_funcs = M.single_layer_functionals(G, attr=attr, seed=SEED)

    for comp, fkey in SINGLE_COMPONENTS.items():
        vals = cfg_rows[fkey]
        sd = N.summarize(vals)["sd"]
        phi_real = real_funcs[fkey]
        res = measure_false_fail(vals, phi_real, sd, q=95)
        res.update({"functional": fkey, "phi_real": float(phi_real),
                    "null_sd": float(sd), "null_sampler": "config",
                    "n_null_finite": int(len(finite(vals)))})
        out["components"][comp] = res
        print(f"  {comp}({fkey}): t95={res['threshold']:.3f} "
              f"false_fail={res['false_fail_rate']:.4f} "
              f"(n_test={res['n_test']})")

    # S1 also reports r_a (attribute assortativity) when attr exists; we keep
    # r_deg as the headline S1 functional but record r_a calibration too.
    if attr is not None:
        ra_vals = cfg_rows["r_a"]
        sd = N.summarize(ra_vals)["sd"]
        phi_real = real_funcs["r_a"]
        res = measure_false_fail(ra_vals, phi_real, sd, q=95)
        res.update({"functional": "r_a", "phi_real": float(phi_real),
                    "null_sd": float(sd), "null_sampler": "config",
                    "n_null_finite": int(len(finite(ra_vals)))})
        out["components"]["S1_r_a"] = res
        print(f"  S1_r_a: t95={res['threshold']:.3f} "
              f"false_fail={res['false_fail_rate']:.4f}")

    # store pc null too (part of S5) for completeness
    pc_vals = cfg_rows["pc"]
    sd = N.summarize(pc_vals)["sd"]
    phi_real = real_funcs["pc"]
    res_pc = measure_false_fail(pc_vals, phi_real, sd, q=95)
    res_pc.update({"functional": "pc", "phi_real": float(phi_real),
                   "null_sd": float(sd), "null_sampler": "config",
                   "n_null_finite": int(len(finite(pc_vals)))})
    out["components"]["S5_pc"] = res_pc

    # ---- S2 via multiplex layer-shuffle null ----
    v_full, _ = M.multiplex_profile_vector(layers, nodes)

    def s2_gap(L, Nn):
        v_h, _ = M.multiplex_profile_vector(L, Nn)
        mask = np.isfinite(v_full) & np.isfinite(v_h)
        if not np.any(mask):
            return float("nan")
        return float(np.sqrt(np.sum((v_full[mask] - v_h[mask]) ** 2)))

    s2_null = []
    for s in range(N_NULL):
        H = N.layer_shuffle_sample(layers, nodes, SEED + 1 + s)
        s2_null.append(s2_gap(H, nodes))
    s2_sd = N.summarize(s2_null)["sd"]
    # phi_real for S2 is the Frobenius "gap" of the target vs itself = 0
    res_s2 = measure_false_fail(s2_null, 0.0, s2_sd, q=95)
    res_s2.update({"functional": "S2_frob_gap", "phi_real": 0.0,
                   "null_sd": float(s2_sd), "null_sampler": "layer_shuffle",
                   "n_null_finite": int(len(finite(s2_null)))})
    out["components"]["S2"] = res_s2
    print(f"  S2: t95={res_s2['threshold']:.3f} "
          f"false_fail={res_s2['false_fail_rate']:.4f} "
          f"(n_test={res_s2['n_test']})")

    # ---- S3 community overlap via config-model null on target layer ----
    ref_cover = M.detect_communities(G, method="greedy", seed=SEED)
    s3_real = M.community_overlap_S3(G, ref_cover, nodes, method="greedy",
                                     seed=SEED)["S3"]  # ~0 (self vs self)
    s3_null = []
    for s in range(N_NULL):
        H = N.config_model_sample(G, SEED + 1 + s)
        # relabel nulls share node ids with G via configuration_model on degseq;
        # but config_model_sample returns integer-labeled graph on 0..n-1.
        # Map detected communities on H against the reference cover by position.
        val = M.community_overlap_S3(H, ref_cover, nodes, method="greedy",
                                     seed=SEED)["S3"]
        s3_null.append(val)
    s3_sd = N.summarize(s3_null)["sd"]
    res_s3 = measure_false_fail(s3_null, s3_real, s3_sd, q=95)
    res_s3.update({"functional": "S3", "phi_real": float(s3_real),
                   "null_sd": float(s3_sd), "null_sampler": "config",
                   "n_null_finite": int(len(finite(s3_null)))})
    out["components"]["S3"] = res_s3
    print(f"  S3: t95={res_s3['threshold']:.3f} "
          f"false_fail={res_s3['false_fail_rate']:.4f} "
          f"(n_test={res_s3['n_test']})")

    return out, {"cfg_rows": cfg_rows, "s2_null": s2_null, "s3_null": s3_null,
                 "real_funcs": real_funcs, "s2_sd": s2_sd, "s3_sd": s3_sd,
                 "s3_real": s3_real}


# ---------------------------------------------------------------------------
# (b) REAL-VS-REAL FLOOR distribution
# ---------------------------------------------------------------------------

def real_vs_real_dataset(name, ds, n_rep=N_FLOOR):
    layers, nodes = ds["layers"], ds["nodes"]
    G = layers[ds["target_layer"]]
    attr = ds["attr"]
    print(f"[{name}] real-vs-real floor over {n_rep} splits ...")

    comp_floor = {c: [] for c in ("S1", "S1_r_a", "S4", "S5", "S5_R", "S5_pc", "S2", "S3")}

    ref_cover = M.detect_communities(G, method="greedy", seed=SEED)

    for r in range(n_rep):
        sd_seed = SEED + r
        # single-layer floor (uses a small internal null per call -> keep n_null small)
        rv = F.real_vs_real_single(G, attr=attr, split="node", seed=sd_seed,
                                   n_null=50, null_sampler="config")
        comp_floor["S1"].append(rv["r_deg"]["D_phi"])
        comp_floor["S4"].append(rv["beta"]["D_phi"])
        comp_floor["S5"].append(rv["lambda2"]["D_phi"])
        comp_floor["S5_pc"].append(rv["pc"]["D_phi"])
        comp_floor["S5_R"].append(rv["R_targ"]["D_phi"])
        if attr is not None:
            comp_floor["S1_r_a"].append(rv["r_a"]["D_phi"])

        # multiplex floor
        rvm = F.real_vs_real_multiplex(layers, nodes, seed=sd_seed, n_null=50)
        comp_floor["S2"].append(rvm["S2_standardized"])

        # S3 floor: split nodes, detect on each half subgraph, compare to ref
        a, b = F.random_node_split(nodes, seed=sd_seed)
        GA = G.subgraph(a).copy()
        GB = G.subgraph(b).copy()
        s3a = M.community_overlap_S3(GA, ref_cover, a, method="greedy", seed=SEED)["S3"]
        s3b = M.community_overlap_S3(GB, ref_cover, b, method="greedy", seed=SEED)["S3"]
        # floor as |S3(A)-S3(B)| standardized by the S3 config null SD computed once
        comp_floor["S3"].append(abs(s3a - s3b) if (np.isfinite(s3a) and np.isfinite(s3b)) else float("nan"))

    summary = {}
    for c, vals in comp_floor.items():
        arr = finite(vals)
        if len(arr) == 0:
            summary[c] = {"n": 0}
            continue
        summary[c] = {
            "n": int(len(arr)),
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "median": float(np.median(arr)),
            "q05": float(np.percentile(arr, 5)),
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
            "q95": float(np.percentile(arr, 95)),
            "min": float(np.min(arr)), "max": float(np.max(arr)),
        }
    for c in summary:
        if summary[c].get("n", 0):
            print(f"  {c}: floor median D_phi={summary[c]['median']:.3f} "
                  f"[q05={summary[c]['q05']:.3f}, q95={summary[c]['q95']:.3f}]")
    return {"dataset": name, "n_rep": n_rep, "components": summary,
            "raw": {c: [float(x) for x in v] for c, v in comp_floor.items()}}


# ---------------------------------------------------------------------------
# (c) CLASSICAL ANCHOR: DCSBM (single-layer) + correlated-multiplex (S2)
# ---------------------------------------------------------------------------

def classical_anchor_dataset(name, ds, cache):
    layers, nodes = ds["layers"], ds["nodes"]
    G = layers[ds["target_layer"]]
    attr = ds["attr"]
    print(f"[{name}] classical anchor (DCSBM + correlated-multiplex) ...")

    real_funcs = cache["real_funcs"]
    cfg_rows = cache["cfg_rows"]
    null_sd = {k: N.summarize(cfg_rows[k])["sd"]
               for k in ("r_deg", "r_a", "beta", "lambda2", "pc", "R_targ")}

    # fit + sample DCSBM
    model = CL.fit_dcsbm(G, method="greedy", seed=SEED)
    out = {"dataset": name, "target_layer": ds["target_layer"],
           "n_blocks": int(model["n_blocks"]), "components": {}}

    # average over a few seeds to stabilize the classical D_phi
    n_samp = 20
    accum = {fk: [] for fk in ("r_deg", "beta", "lambda2", "pc", "r_a", "R_targ")}
    for s in range(n_samp):
        Gs = CL.sample_dcsbm(model, seed=SEED + 1 + s)
        # transfer the target attribute onto sampled nodes (same node ids)
        if attr is not None:
            for nd in Gs.nodes():
                if G.has_node(nd) and attr in G.nodes[nd]:
                    Gs.nodes[nd][attr] = G.nodes[nd][attr]
        f = M.single_layer_functionals(Gs, attr=attr, seed=SEED)
        for fk in accum:
            accum[fk].append(f[fk])

    comp_map = {"S1": "r_deg", "S4": "beta", "S5": "lambda2", "S5_R": "R_targ", "S5_pc": "pc"}
    if attr is not None:
        comp_map["S1_r_a"] = "r_a"
    for comp, fk in comp_map.items():
        phi_sim = float(np.nanmean(finite(accum[fk]))) if len(finite(accum[fk])) else float("nan")
        sd = null_sd[fk]
        dphi = M.standardized_divergence(phi_sim, real_funcs[fk], sd)
        out["components"][comp] = {
            "functional": fk, "phi_classical_mean": phi_sim,
            "phi_real": float(real_funcs[fk]), "null_sd": float(sd),
            "D_phi": float(dphi), "n_samples": n_samp}
        print(f"  {comp}({fk}): classical D_phi={dphi:.3f}")

    # correlated-multiplex for S2 (needs exactly the first 2 layers)
    names = list(layers.keys())
    two = {names[0]: layers[names[0]], names[1]: layers[names[1]]}
    try:
        mmodel = CL.fit_correlated_multiplex(two, nodes, seed=SEED)
        v_full, _ = M.multiplex_profile_vector(two, nodes)
        s2_sd2 = []
        # null SD of the Frobenius gap on this 2-layer target (layer shuffle)
        for s in range(N_NULL):
            H = N.layer_shuffle_sample(two, nodes, SEED + 1 + s)
            vh, _ = M.multiplex_profile_vector(H, nodes)
            mask = np.isfinite(v_full) & np.isfinite(vh)
            if np.any(mask):
                s2_sd2.append(float(np.sqrt(np.sum((v_full[mask] - vh[mask]) ** 2))))
        sd2 = N.summarize(s2_sd2)["sd"]
        gaps = []
        for s in range(20):
            ls, nl2, _ = CL.sample_correlated_multiplex(mmodel, seed=SEED + 1 + s)
            # align layer names to the real two-layer target
            ls_named = {names[0]: list(ls.values())[0], names[1]: list(ls.values())[1]}
            g = M.S2_aggregate(ls_named, two, nl2, nodes, null_sd=None)
            gaps.append(g)
        s2_raw = float(np.nanmean(finite(gaps))) if len(finite(gaps)) else float("nan")
        s2_dphi = (s2_raw / sd2) if (np.isfinite(sd2) and sd2 > 0 and np.isfinite(s2_raw)) else float("nan")
        out["components"]["S2"] = {
            "functional": "S2_frob_gap", "phi_classical_raw_mean": s2_raw,
            "null_sd": float(sd2), "D_phi": float(s2_dphi),
            "tau_hat": float(mmodel["tau"]), "rho_obs": float(mmodel["rho_obs"])}
        print(f"  S2: classical D_phi={s2_dphi:.3f} (tau_hat={mmodel['tau']:.3f})")
    except Exception as e:
        out["components"]["S2"] = {"error": str(e)}
        print(f"  S2 classical failed: {e}")

    # S3 classical: detect communities on a DCSBM sample, compare to ref cover
    ref_cover = M.detect_communities(G, method="greedy", seed=SEED)
    s3_vals = []
    for s in range(n_samp):
        Gs = CL.sample_dcsbm(model, seed=SEED + 1 + s)
        s3_vals.append(M.community_overlap_S3(Gs, ref_cover, nodes,
                                              method="greedy", seed=SEED)["S3"])
    s3_sd = cache["s3_sd"]
    s3_real = cache["s3_real"]
    phi_s3 = float(np.nanmean(finite(s3_vals))) if len(finite(s3_vals)) else float("nan")
    s3_dphi = M.standardized_divergence(phi_s3, s3_real, s3_sd)
    out["components"]["S3"] = {"functional": "S3", "phi_classical_mean": phi_s3,
                               "phi_real": float(s3_real), "null_sd": float(s3_sd),
                               "D_phi": float(s3_dphi), "n_samples": n_samp}
    print(f"  S3: classical D_phi={s3_dphi:.3f}")
    return out


# ---------------------------------------------------------------------------
# Assemble the sandwich
# ---------------------------------------------------------------------------

def assemble_sandwich(false_fail, real_vs_real, classical):
    """null-floor (threshold scale=1 ref) < classical < real-vs-real per comp.

    We report, per dataset+component:
      - null_floor: the 95th-pct standardized null divergence threshold t95
        (the boundary the null itself sits at -- by construction ~ the null
        upper edge; the null *center* is ~0).
      - classical: classical-model D_phi vs real.
      - real_vs_real: median real-vs-real floor D_phi.
    A well-ordered sandwich has classical above the null center and the
    real-vs-real floor as the upper interpretation anchor.
    """
    sw = {}
    comps = ["S1", "S1_r_a", "S2", "S3", "S4", "S5", "S5_R", "S5_pc"]
    for dname in false_fail:
        ff = false_fail[dname]["components"]
        rr = real_vs_real[dname]["components"]
        cl = classical[dname]["components"]
        sw[dname] = {}
        for c in comps:
            if c not in ff and c not in cl:
                continue
            entry = {}
            entry["null_threshold_t95"] = ff.get(c, {}).get("threshold_full",
                                                            float("nan"))
            entry["null_false_fail_rate"] = ff.get(c, {}).get("false_fail_rate",
                                                              float("nan"))
            entry["classical_D_phi"] = cl.get(c, {}).get("D_phi", float("nan"))
            entry["real_vs_real_median"] = rr.get(c, {}).get("median", float("nan"))
            entry["real_vs_real_q95"] = rr.get(c, {}).get("q95", float("nan"))
            # ordering check: classical should sit above ~0 (null center) and
            # below/around the real-vs-real upper floor is NOT required (classical
            # is a weak generator); we just record the three rungs.
            sw[dname][c] = entry
    return sw


def main():
    np.random.seed(SEED)
    print("=" * 70)
    print("Experiment E0: calibration + interpretation floors (seed=42)")
    print("=" * 70)
    dsets = load_datasets()

    false_fail = {}
    caches = {}
    print("\n--- (a) per-component null calibration + false-FAIL ---")
    for name, ds in dsets.items():
        res, cache = calibrate_dataset(name, ds)
        false_fail[name] = res
        caches[name] = cache
    jdump(false_fail, "false_fail.json")

    print("\n--- (b) real-vs-real floor ---")
    real_vs_real = {}
    for name, ds in dsets.items():
        real_vs_real[name] = real_vs_real_dataset(name, ds)
    jdump(real_vs_real, "real_vs_real.json")

    print("\n--- (c) classical anchor ---")
    classical = {}
    for name, ds in dsets.items():
        classical[name] = classical_anchor_dataset(name, ds, caches[name])
    jdump(classical, "classical_anchor.json")

    print("\n--- sandwich assembly ---")
    sandwich = assemble_sandwich(false_fail, real_vs_real, classical)
    jdump(sandwich, "sandwich.json")

    # Print summary of per-component false-FAIL rates (the headline numbers)
    print("\n=== MEASURED PER-COMPONENT FALSE-FAIL RATES (target [0.02,0.08]) ===")
    for name in false_fail:
        print(f"[{name}]")
        for c in ("S1", "S2", "S3", "S4", "S5"):
            r = false_fail[name]["components"].get(c, {})
            print(f"   {c}: false_fail={r.get('false_fail_rate')}  "
                  f"(t95={r.get('threshold')}, n_test={r.get('n_test')})")
    print("\nE0 calibration complete.")
    return false_fail, real_vs_real, classical, sandwich


if __name__ == "__main__":
    main()
