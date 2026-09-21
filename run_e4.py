"""run_e4.py -- Experiment E4: LLM-GABM validation + ablations + baseline discordance.

Paper A. USES THE LLM (gpt-4o-mini main; gpt-3.5-turbo/gpt-4o-mini/gpt-4o model-size).

Pipeline
  0. Smoke-test API + verify each model id (done in __main__ guard).
  1. Build the 2-layer real target from CS-Aarhus (friendship / professional roles).
  2. Compute the SANDWICH anchors once on the real target:
       null-floor (null-vs-real) < classical (DCSBM/CMSBM-vs-real) < real-vs-real.
  3. MAIN GRID: persona_richness {none,demographic,rich} x recommender {off,on},
     3 seeds (18 runs), n=80, rounds=4, 2 layers (gpt-4o-mini). For each cell:
       full SFP profile vs Aarhus + per-cell baselines (IDGG, degree-MMD, control-MMD).
  4. DISCORDANCE: Kendall-tau(baseline order, SFP order), threshold-sweep discordance
     rate, control-contrast.
  5. ABLATIONS: persona-richness effect on S1 (rank corr); recommender effect on
     S3 / community-overlap (paired across seeds).
  6. MODEL-SIZE ablation: cell (demographic, off), models {3.5-turbo, 4o-mini, 4o},
     3 seeds, smaller config (n=50, rounds=3) so gpt-4o stays under 1200 calls.

Everything cached; fixed seed 42; raw outputs -> results/gabm/.
"""
import os
import sys
import json
import time
import hashlib

import numpy as np
import networkx as nx
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

from sfp import gabm, metrics as M, nulls as N, baselines as B, floor as F
from sfp import data, classical as CL

RESULTS = os.path.join(HERE, "results", "gabm")
FIGS = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

SEED = 42
N_NULL = 150          # null-ensemble size for D_phi / floor
SINGLE_FUNCS = ["r_deg", "beta", "lambda2", "pc"]   # r_a undefined (Aarhus has no attr)

# main-grid config
GRID_N = 80
GRID_ROUNDS = 4
GRID_CAND_K = 6
SEEDS = [42, 43, 44]
RICHNESS = ["none", "demographic", "rich"]
RECOMMENDER = [False, True]

# model-size sub-grid (smaller so gpt-4o <= 1200 calls): 50*3*2 = 300 calls/seed
MS_N = 50
MS_ROUNDS = 3
MS_MODELS = ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"]
MS_SEEDS = [42, 43, 44]

MAX_CALLS_TOTAL = 30000     # global guard; real spend << this
GPT4O_CAP = 1200


# ---------------------------------------------------------------------------
# Build the 2-layer Aarhus target
# ---------------------------------------------------------------------------

def _union_graph(graphs, nodes):
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for g in graphs:
        G.add_edges_from(g.edges())
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def build_aarhus_2layer():
    """friendship = union(facebook,leisure,lunch); professional = union(work,coauthor)."""
    layers5, nodes = data.load_aarhus()
    fr = _union_graph([layers5["facebook"], layers5["leisure"], layers5["lunch"]], nodes)
    pr = _union_graph([layers5["work"], layers5["coauthor"]], nodes)
    return {"friendship": fr, "professional": pr}, nodes


# ---------------------------------------------------------------------------
# SFP profile of a simulated 2-layer multiplex vs the real 2-layer target
# ---------------------------------------------------------------------------

def real_single_null_sd(real_layers, n_null=N_NULL, seed=SEED):
    """Per-layer null SD of each single-layer functional on the REAL target."""
    out = {}
    for ly, G in real_layers.items():
        ens = N.ensemble_single(G, attr=None, n_samples=n_null, base_seed=seed,
                                sampler="config")
        out[ly] = {k: N.summarize(ens[k])["sd"] for k in SINGLE_FUNCS}
    return out


def real_single_phi(real_layers):
    out = {}
    for ly, G in real_layers.items():
        f = M.single_layer_functionals(G, attr=None, seed=SEED)
        out[ly] = {k: f[k] for k in SINGLE_FUNCS}
    return out


def multiplex_null_sd(real_layers, real_nodes, n_null=N_NULL, seed=SEED):
    """Layer-shuffle null SD of the Frobenius gap on the real target (for S2)."""
    v_full, _ = M.multiplex_profile_vector(real_layers, real_nodes)
    gaps = []
    for s in range(n_null):
        H = N.layer_shuffle_sample(real_layers, real_nodes, seed + 1 + s)
        v_h, _ = M.multiplex_profile_vector(H, real_nodes)
        mask = np.isfinite(v_full) & np.isfinite(v_h)
        if np.any(mask):
            gaps.append(float(np.sqrt(np.sum((v_full[mask] - v_h[mask]) ** 2))))
    return N.summarize(gaps)["sd"]


def sfp_profile(sim_layers, sim_nodes, real_layers, real_nodes,
                real_phi, real_sd, mx_null_sd, ref_cover):
    """Full SFP profile of sim vs real. Returns dict of component D_phi scalars.

    Single-layer: per-layer r_deg,beta,lambda2,pc -> D_phi standardized by real
    null SD; S1 = mean of friendship-layer single-layer D_phi (primary social
    layer). Multiplex S2 standardized by layer-shuffle null. Community S3 via
    reference-cover overlap on the friendship layer.
    """
    comp = {}
    # single-layer per layer
    per_layer = {}
    for ly in real_layers:
        G = sim_layers[ly]
        f = M.single_layer_functionals(G, attr=None, seed=SEED)
        d = {}
        for k in SINGLE_FUNCS:
            d[k] = M.standardized_divergence(f[k], real_phi[ly][k], real_sd[ly][k])
        per_layer[ly] = {"phi": {k: f[k] for k in SINGLE_FUNCS}, "D": d}
    comp["per_layer"] = per_layer
    # S1 = mean single-layer D_phi over BOTH layers (overall single-layer error)
    all_d = []
    for ly in per_layer:
        for k in SINGLE_FUNCS:
            v = per_layer[ly]["D"][k]
            if np.isfinite(v):
                all_d.append(v)
    comp["S1"] = float(np.mean(all_d)) if all_d else float("nan")
    # S1 on the friendship layer only (richness ablation target)
    fr_d = [per_layer["friendship"]["D"][k] for k in SINGLE_FUNCS
            if np.isfinite(per_layer["friendship"]["D"][k])]
    comp["S1_friendship"] = float(np.mean(fr_d)) if fr_d else float("nan")
    # S2 multiplex
    s2 = M.S2_aggregate(sim_layers, real_layers, sim_nodes, real_nodes,
                        null_sd=mx_null_sd)
    comp["S2"] = s2
    # S3 community overlap on friendship layer vs reference cover
    s3 = M.community_overlap_S3(sim_layers["friendship"], ref_cover,
                               list(sim_layers["friendship"].nodes()),
                               method="greedy", seed=SEED)
    comp["S3"] = s3["S3"]
    comp["S3_detail"] = s3
    # overall SFP score = mean of standardized components (S1,S2,S3 same scale-ish)
    parts = [comp["S1"], comp["S2"], comp["S3"]]
    comp["SFP"] = float(np.nanmean(parts))
    return comp


# ---------------------------------------------------------------------------
# Per-cell baselines (computed on the friendship layer, the primary social layer)
# ---------------------------------------------------------------------------

def cell_baselines(sim_layers, real_layers, seed=SEED):
    Gs = sim_layers["friendship"]
    Gr = real_layers["friendship"]
    idgg = B.idgg_fidelity_score(Gs, Gr)["score"]
    degmmd = B.degree_mmd(Gs, Gr)["mmd2"]
    ctrl = B.control_mmd(Gs, Gr, seed=seed)["mmd2"]
    return {"idgg": idgg, "degree_mmd": degmmd, "control_mmd": ctrl}


# ---------------------------------------------------------------------------
# Sandwich anchors on the real target
# ---------------------------------------------------------------------------

def compute_sandwich(real_layers, real_nodes, real_phi, real_sd, mx_null_sd,
                     ref_cover):
    """Anchors: null-floor (null-vs-real), classical (DCSBM/CMSBM-vs-real),
    real-vs-real floor. Returns S1/S2/S3 for each anchor (averaged where needed)."""
    out = {}

    # ---- null floor: SFP of a null draw vs real (lower bound) ----
    s1s, s2s, s3s = [], [], []
    for s in range(20):
        sd = SEED + 100 + s
        null_layers = {}
        for ly, G in real_layers.items():
            null_layers[ly] = N.config_model_sample(G, sd)
            null_layers[ly].add_nodes_from(real_nodes)
        prof = sfp_profile(null_layers, real_nodes, real_layers, real_nodes,
                           real_phi, real_sd, mx_null_sd, ref_cover)
        s1s.append(prof["S1"]); s2s.append(prof["S2"]); s3s.append(prof["S3"])
    out["null_floor"] = {"S1": float(np.nanmean(s1s)), "S2": float(np.nanmean(s2s)),
                         "S3": float(np.nanmean(s3s))}

    # ---- classical: DCSBM per-layer + CMSBM multiplex vs real ----
    s1s, s2s, s3s = [], [], []
    for s in range(10):
        sd = SEED + 200 + s
        cl_layers = {}
        for ly, G in real_layers.items():
            mdl = CL.fit_dcsbm(G, method="greedy", seed=sd)
            cl_layers[ly] = CL.sample_dcsbm(mdl, seed=sd)
            cl_layers[ly].add_nodes_from(real_nodes)
        prof = sfp_profile(cl_layers, real_nodes, real_layers, real_nodes,
                           real_phi, real_sd, mx_null_sd, ref_cover)
        s1s.append(prof["S1"]); s3s.append(prof["S3"])
        # multiplex S2 from the fitted CMSBM (captures inter-layer correlation)
        cmdl = CL.fit_correlated_multiplex(real_layers, real_nodes, seed=sd)
        clay, cnodes, _ = CL.sample_correlated_multiplex(cmdl, seed=sd)
        clay2 = {"friendship": clay["layer1"], "professional": clay["layer2"]}
        s2 = M.S2_aggregate(clay2, real_layers, cnodes, real_nodes, null_sd=mx_null_sd)
        s2s.append(s2)
    out["classical"] = {"S1": float(np.nanmean(s1s)), "S2": float(np.nanmean(s2s)),
                        "S3": float(np.nanmean(s3s))}

    # ---- real-vs-real floor (single-layer + multiplex) ----
    s1_per = []
    for ly, G in real_layers.items():
        rr = F.real_vs_real_single(G, attr=None, split="node", seed=SEED,
                                   n_null=N_NULL, null_sampler="config")
        for k in SINGLE_FUNCS:
            v = rr[k]["D_phi"]
            if np.isfinite(v):
                s1_per.append(v)
    mxfloor = F.real_vs_real_multiplex(real_layers, real_nodes, seed=SEED, n_null=N_NULL)
    # S3 floor: split-half community overlap on friendship layer vs ref cover
    a, b = F.random_node_split(real_nodes, seed=SEED)
    GA = real_layers["friendship"].subgraph(a).copy()
    s3_floor = M.community_overlap_S3(GA, ref_cover, list(GA.nodes()),
                                      method="greedy", seed=SEED)["S3"]
    out["real_vs_real"] = {"S1": float(np.nanmean(s1_per)),
                           "S2": mxfloor["S2_standardized"], "S3": s3_floor}
    return out


# ---------------------------------------------------------------------------
# GABM run with cache (one client per model, shared cache across cells)
# ---------------------------------------------------------------------------

def run_cell(client, n, rounds, seed, richness, recommender):
    sim_layers, personas, meta = gabm.run_gabm(
        client, n=n, rounds=rounds, cand_k=GRID_CAND_K, seed=seed,
        persona_richness=richness, recommender=recommender,
        layers=("friendship", "professional"))
    sim_nodes = list(personas.keys())
    return sim_layers, sim_nodes, meta


# ---------------------------------------------------------------------------
# Discordance analysis
# ---------------------------------------------------------------------------

def discordance_analysis(profiles_rows):
    """Kendall-tau between baseline cell-ordering and SFP cell-ordering, a
    threshold-sweep discordance rate, and the control-contrast.

    'Truth' proxy: the real-vs-real-anchored SFP score (lower=better). We test
    whether each baseline (IDGG, degree-MMD) ranks cells the same way as SFP,
    and whether the CONTROL metric discords AND fails to track truth.
    """
    cells = [r["cell"] for r in profiles_rows]
    sfp = np.array([r["SFP"] for r in profiles_rows], dtype=float)
    idgg = np.array([r["idgg"] for r in profiles_rows], dtype=float)
    degmmd = np.array([r["degree_mmd"] for r in profiles_rows], dtype=float)
    ctrl = np.array([r["control_mmd"] for r in profiles_rows], dtype=float)

    def safe_tau(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 3:
            return float("nan"), float("nan")
        t, p = stats.kendalltau(x[m], y[m])
        return float(t), float(p)

    tau_idgg, p_idgg = safe_tau(idgg, sfp)
    tau_deg, p_deg = safe_tau(degmmd, sfp)
    tau_ctrl, p_ctrl = safe_tau(ctrl, sfp)

    # threshold-sweep discordance: over a sweep of SFP cutoffs, fraction of cell
    # PAIRS where baseline ranking disagrees with SFP ranking on which is better.
    def pair_discordance(base):
        m = np.isfinite(base) & np.isfinite(sfp)
        bx, sx = base[m], sfp[m]
        disc = 0; tot = 0
        for i in range(len(bx)):
            for j in range(i + 1, len(bx)):
                if sx[i] == sx[j]:
                    continue
                tot += 1
                # both metrics: lower=better. concordant if same sign of diff.
                if np.sign(bx[i] - bx[j]) != np.sign(sx[i] - sx[j]):
                    disc += 1
        return float(disc / tot) if tot else float("nan")

    return {
        "n_cells": len(cells),
        "cells": cells,
        "kendall_tau": {
            "idgg_vs_sfp": {"tau": tau_idgg, "p": p_idgg},
            "degree_mmd_vs_sfp": {"tau": tau_deg, "p": p_deg},
            "control_mmd_vs_sfp": {"tau": tau_ctrl, "p": p_ctrl},
        },
        "pair_discordance_rate": {
            "idgg": pair_discordance(idgg),
            "degree_mmd": pair_discordance(degmmd),
            "control_mmd": pair_discordance(ctrl),
        },
        "control_contrast": {
            "note": ("control_mmd should discord with SFP (high pair-discordance / "
                     "low |tau|) AND fail to track truth -- demonstrating that a "
                     "high-resolution but structurally-irrelevant metric produces "
                     "discordance without diagnostic value."),
            "control_tau_abs": abs(tau_ctrl) if np.isfinite(tau_ctrl) else float("nan"),
            "idgg_tau_abs": abs(tau_idgg) if np.isfinite(tau_idgg) else float("nan"),
        },
    }


# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------

def ablation_richness(profiles_rows):
    """Persona-richness effect on S1: rank correlation between richness level
    (none<demographic<rich -> 0,1,2) and S1 (lower S1 = better fidelity)."""
    rank = {"none": 0, "demographic": 1, "rich": 2}
    xs, ys = [], []
    by_level = {k: [] for k in rank}
    for r in profiles_rows:
        if r["recommender"]:   # hold recommender off for clean richness effect
            continue
        lvl = r["richness"]
        s1 = r["S1_friendship"]
        if np.isfinite(s1):
            xs.append(rank[lvl]); ys.append(s1)
            by_level[lvl].append(s1)
    xs, ys = np.array(xs, float), np.array(ys, float)
    if len(xs) >= 3 and np.std(xs) > 0 and np.std(ys) > 0:
        rho, p = stats.spearmanr(xs, ys)
        tau, ptau = stats.kendalltau(xs, ys)
    else:
        rho = p = tau = ptau = float("nan")
    return {
        "metric": "S1_friendship (mean single-layer D_phi on friendship layer)",
        "richness_rank": rank,
        "spearman_rho": float(rho), "spearman_p": float(p),
        "kendall_tau": float(tau), "kendall_p": float(ptau),
        "mean_S1_by_level": {k: (float(np.mean(v)) if v else float("nan"))
                             for k, v in by_level.items()},
        "n_points": int(len(xs)),
        "interpretation": "negative rho => richer personas lower S1 (better S1 fidelity)",
    }


def ablation_recommender(profiles_rows):
    """Recommender effect on S3/community-overlap, paired across seeds within
    each richness level. Paired t-test (off vs on)."""
    # index by (richness, seed) -> {off: S3, on: S3}
    table = {}
    for r in profiles_rows:
        key = (r["richness"], r["seed"])
        table.setdefault(key, {})[r["recommender"]] = r["S3"]
    off, on = [], []
    for key, d in table.items():
        if False in d and True in d and np.isfinite(d[False]) and np.isfinite(d[True]):
            off.append(d[False]); on.append(d[True])
    off, on = np.array(off, float), np.array(on, float)
    if len(off) >= 2:
        tstat, pval = stats.ttest_rel(on, off)
        wil = stats.wilcoxon(on, off) if len(off) >= 1 and np.any(on != off) else None
    else:
        tstat = pval = float("nan"); wil = None
    return {
        "metric": "S3 community-overlap (friendship layer) vs reference cover",
        "n_pairs": int(len(off)),
        "mean_S3_off": float(np.mean(off)) if len(off) else float("nan"),
        "mean_S3_on": float(np.mean(on)) if len(on) else float("nan"),
        "mean_delta_on_minus_off": float(np.mean(on - off)) if len(off) else float("nan"),
        "paired_t_stat": float(tstat), "paired_t_p": float(pval),
        "wilcoxon_stat": float(wil.statistic) if wil else float("nan"),
        "wilcoxon_p": float(wil.pvalue) if wil else float("nan"),
        "interpretation": ("positive delta => recommender raises S3 (worsens "
                           "community-overlap fidelity via exposure homogenization)"),
    }


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    t0 = time.time()
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    # ---------- smoke test + model verification ----------
    say("== smoke test + model verification ==")
    model_status = {}
    smoke_client = gabm.LLMClient(model="gpt-4o-mini", max_calls=MAX_CALLS_TOTAL)
    say(f"verify gpt-4o-mini: {smoke_client.verify_model()}")
    r1, c1 = smoke_client.complete("Reply with ONLY the JSON list [1,2]. Example: [1,2]")
    r2, c2 = smoke_client.complete("Reply with ONLY the JSON list [5,6]. Example: [5,6]")
    say(f"smoke r1={r1!r} cache={c1}  r2={r2!r} cache={c2}")
    for m in MS_MODELS:
        cc = gabm.LLMClient(model=m, max_calls=1)
        ok = cc.verify_model()
        model_status[m] = bool(ok)
        say(f"verify {m}: {ok}")
    # fall back if gpt-4o unavailable
    ms_models = [m for m in MS_MODELS if model_status.get(m)]
    gpt4o_available = model_status.get("gpt-4o", False)
    if not gpt4o_available:
        say("WARNING: gpt-4o unavailable on this key; model-size ablation falls "
            "back to available models and this is documented.")

    # ---------- build real target + sandwich anchors ----------
    say("== build Aarhus 2-layer target ==")
    real_layers, real_nodes = build_aarhus_2layer()
    say(f"friendship edges={real_layers['friendship'].number_of_edges()} "
        f"professional edges={real_layers['professional'].number_of_edges()} "
        f"n={len(real_nodes)}")
    real_phi = real_single_phi(real_layers)
    real_sd = real_single_null_sd(real_layers)
    mx_null_sd = multiplex_null_sd(real_layers, real_nodes)
    ref_cover = M.detect_communities(real_layers["friendship"], method="greedy", seed=SEED)
    say(f"reference cover: {len(ref_cover)} communities; mx_null_sd={mx_null_sd:.4f}")

    say("== sandwich anchors ==")
    sandwich = compute_sandwich(real_layers, real_nodes, real_phi, real_sd,
                                mx_null_sd, ref_cover)
    say(f"sandwich: {json.dumps(sandwich)}")

    # ---------- MAIN GRID ----------
    say("== MAIN GRID: 18 cells (gpt-4o-mini) ==")
    main_client = gabm.LLMClient(model="gpt-4o-mini", max_calls=MAX_CALLS_TOTAL)
    profiles_rows = []
    per_cell_runs = {}     # (richness,rec,seed) -> sim graphs (for ablation reuse)
    for richness in RICHNESS:
        for rec in RECOMMENDER:
            for seed in SEEDS:
                cell = f"{richness}/{'on' if rec else 'off'}"
                sim_layers, sim_nodes, meta = run_cell(
                    main_client, GRID_N, GRID_ROUNDS, seed, richness, rec)
                prof = sfp_profile(sim_layers, sim_nodes, real_layers, real_nodes,
                                   real_phi, real_sd, mx_null_sd, ref_cover)
                base = cell_baselines(sim_layers, real_layers)
                row = {
                    "cell": cell, "richness": richness, "recommender": rec,
                    "seed": seed,
                    "S1": prof["S1"], "S1_friendship": prof["S1_friendship"],
                    "S2": prof["S2"], "S3": prof["S3"], "SFP": prof["SFP"],
                    "idgg": base["idgg"], "degree_mmd": base["degree_mmd"],
                    "control_mmd": base["control_mmd"],
                    "fr_edges": sim_layers["friendship"].number_of_edges(),
                    "pr_edges": sim_layers["professional"].number_of_edges(),
                    "completed": meta["completed"],
                }
                profiles_rows.append(row)
                per_cell_runs[(richness, rec, seed)] = prof
                say(f"  {cell} seed={seed}: SFP={prof['SFP']:.3f} "
                    f"S1={prof['S1']:.2f} S2={prof['S2']:.2f} S3={prof['S3']:.3f} "
                    f"idgg={base['idgg']:.4f} calls={main_client.calls}")

    # ---------- DISCORDANCE ----------
    say("== discordance analysis ==")
    # aggregate per-cell (mean over seeds) for cell-level ordering
    cell_means = {}
    for r in profiles_rows:
        cell_means.setdefault(r["cell"], []).append(r)
    agg_rows = []
    for cell, rows in cell_means.items():
        agg_rows.append({
            "cell": cell,
            "SFP": float(np.nanmean([x["SFP"] for x in rows])),
            "idgg": float(np.nanmean([x["idgg"] for x in rows])),
            "degree_mmd": float(np.nanmean([x["degree_mmd"] for x in rows])),
            "control_mmd": float(np.nanmean([x["control_mmd"] for x in rows])),
        })
    discordance = discordance_analysis(agg_rows)
    discordance["per_cell_aggregate"] = agg_rows
    say(f"kendall tau idgg-vs-sfp={discordance['kendall_tau']['idgg_vs_sfp']['tau']:.3f} "
        f"ctrl-vs-sfp={discordance['kendall_tau']['control_mmd_vs_sfp']['tau']:.3f}")

    # ---------- ABLATIONS ----------
    say("== ablations ==")
    abl_rich = ablation_richness(profiles_rows)
    abl_rec = ablation_recommender(profiles_rows)
    ablations = {"persona_richness_S1": abl_rich, "recommender_S3": abl_rec}
    say(f"richness->S1 spearman={abl_rich['spearman_rho']:.3f} (p={abl_rich['spearman_p']:.3f})")
    say(f"recommender->S3 delta={abl_rec['mean_delta_on_minus_off']:.4f} "
        f"(paired p={abl_rec['paired_t_p']:.3f})")

    # ---------- MODEL-SIZE ABLATION ----------
    say("== model-size ablation ==")
    model_size = {"config": {"n": MS_N, "rounds": MS_ROUNDS, "cell": "demographic/off"},
                  "models": {}, "gpt4o_available": gpt4o_available,
                  "models_run": ms_models}
    ms_clients = {}
    for m in ms_models:
        cap = GPT4O_CAP if m == "gpt-4o" else MAX_CALLS_TOTAL
        ms_clients[m] = gabm.LLMClient(model=m, max_calls=cap)
    for m in ms_models:
        rows = []
        for seed in MS_SEEDS:
            # guard gpt-4o call budget
            if m == "gpt-4o":
                projected = ms_clients[m].calls + MS_N * MS_ROUNDS * 2
                if projected > GPT4O_CAP:
                    say(f"  gpt-4o seed={seed} skipped to respect {GPT4O_CAP} cap "
                        f"(projected {projected})")
                    continue
            try:
                sim_layers, sim_nodes, meta = run_cell(
                    ms_clients[m], MS_N, MS_ROUNDS, seed, "demographic", False)
            except gabm.BudgetError as e:
                say(f"  {m} seed={seed} budget abort: {e}")
                break
            prof = sfp_profile(sim_layers, sim_nodes, real_layers, real_nodes,
                               real_phi, real_sd, mx_null_sd, ref_cover)
            rows.append({"seed": seed, "S1": prof["S1"], "S2": prof["S2"],
                         "S3": prof["S3"], "SFP": prof["SFP"]})
            say(f"  {m} seed={seed}: SFP={prof['SFP']:.3f} S1={prof['S1']:.2f} "
                f"S2={prof['S2']:.2f} S3={prof['S3']:.3f} calls={ms_clients[m].calls}")
        if rows:
            model_size["models"][m] = {
                "per_seed": rows,
                "mean_S1": float(np.nanmean([r["S1"] for r in rows])),
                "mean_S2": float(np.nanmean([r["S2"] for r in rows])),
                "mean_S3": float(np.nanmean([r["S3"] for r in rows])),
                "mean_SFP": float(np.nanmean([r["SFP"] for r in rows])),
                "calls": ms_clients[m].calls,
            }
    # which components improve with scale (order 3.5 < mini < 4o)
    order = [m for m in ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o"]
             if m in model_size["models"]]
    improvements = {}
    for comp in ["mean_S1", "mean_S2", "mean_S3", "mean_SFP"]:
        seq = [model_size["models"][m][comp] for m in order]
        # improving = monotone decreasing (lower divergence is better)
        mono = all(seq[i] >= seq[i + 1] for i in range(len(seq) - 1)) if len(seq) > 1 else False
        improvements[comp] = {"order": order, "values": seq, "monotone_improving": bool(mono)}
    model_size["improvements"] = improvements
    say(f"model-size order={order} improvements={ {k:v['monotone_improving'] for k,v in improvements.items()} }")

    # ---------- run meta ----------
    total_calls = main_client.calls + smoke_client.calls + sum(c.calls for c in ms_clients.values())
    total_cost = (main_client.est_cost_usd() + smoke_client.est_cost_usd()
                  + sum(c.est_cost_usd() for c in ms_clients.values()))
    gpt4o_calls = ms_clients.get("gpt-4o").calls if "gpt-4o" in ms_clients else 0
    run_meta = {
        "seed": SEED, "n_null": N_NULL,
        "grid": {"n": GRID_N, "rounds": GRID_ROUNDS, "cand_k": GRID_CAND_K,
                 "seeds": SEEDS, "richness": RICHNESS, "recommender": [False, True],
                 "n_cells": len(RICHNESS) * 2 * len(SEEDS)},
        "model_size_config": {"n": MS_N, "rounds": MS_ROUNDS, "seeds": MS_SEEDS,
                              "models": MS_MODELS},
        "model_status": model_status,
        "calls": {
            "smoke": smoke_client.calls,
            "main_grid_gpt-4o-mini": main_client.calls,
            "model_size": {m: ms_clients[m].calls for m in ms_clients},
            "gpt4o_calls": gpt4o_calls, "gpt4o_cap": GPT4O_CAP,
            "total_llm_calls": total_calls,
        },
        "cache_hits": {
            "smoke": smoke_client.cache_hits,
            "main_grid": main_client.cache_hits,
            "model_size": {m: ms_clients[m].cache_hits for m in ms_clients},
        },
        "est_cost_usd": total_cost,
        "wallclock_sec": time.time() - t0,
        "target": "CS-Aarhus 2-layer (friendship=fb+leisure+lunch, professional=work+coauthor)",
    }

    # ---------- save everything ----------
    # profiles.csv
    import csv
    csv_path = os.path.join(RESULTS, "profiles.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "richness", "recommender", "seed", "S1", "S1_friendship",
                    "S2", "S3", "SFP", "idgg", "degree_mmd", "control_mmd",
                    "fr_edges", "pr_edges", "completed"])
        for r in profiles_rows:
            w.writerow([r["cell"], r["richness"], int(r["recommender"]), r["seed"],
                        r["S1"], r["S1_friendship"], r["S2"], r["S3"], r["SFP"],
                        r["idgg"], r["degree_mmd"], r["control_mmd"],
                        r["fr_edges"], r["pr_edges"], int(r["completed"])])

    def dump(name, obj):
        with open(os.path.join(RESULTS, name), "w") as f:
            json.dump(obj, f, indent=2)

    dump("sandwich.json", {"anchors": sandwich, "real_phi": real_phi,
                           "real_null_sd": real_sd, "mx_null_sd": mx_null_sd,
                           "n_communities_ref": len(ref_cover)})
    dump("discordance.json", discordance)
    dump("ablations.json", ablations)
    dump("model_size.json", model_size)
    dump("run_meta.json", run_meta)

    say(f"== DONE: total_calls={total_calls} cost=${total_cost:.4f} "
        f"gpt4o_calls={gpt4o_calls} ==")
    with open(os.path.join(RESULTS, "run_log.txt"), "w") as f:
        f.write("\n".join(log))

    return {"profiles_rows": profiles_rows, "sandwich": sandwich,
            "discordance": discordance, "ablations": ablations,
            "model_size": model_size, "run_meta": run_meta,
            "agg_rows": agg_rows}


if __name__ == "__main__":
    main()
