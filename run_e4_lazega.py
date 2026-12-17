#!/usr/bin/env python3
"""run_e4_lazega.py -- E4 (redesigned 2026-09-22): aligned, density-matched
LLM-GABM on the Lazega law-firm multiplex, scored with the corrected SFP.

Why this replaces run_e4.py (CS-Aarhus): the old grid had no node
correspondence (S3 was an artifact), pooled r_deg/beta/lambda2/pc into "S1",
and let the simulator's density float 2-4x above the target. Here:
  * agents = the 71 real nodes, personas from the real attributes;
  * per-layer choice budgets reproduce each layer's edge count;
  * S1 = 1/2 (D_rdeg + mean_a D_ra),  S3 = 1/2 ((1-NMI)+(1-Omega)) against
    the reference cover of the SAME real layer (aligned ids, Omega = ARI),
    S4 = D_beta,  S5 = 1/2 (D_lambda2 + D_R) with R the Schneider robustness
    index (targeted attack),  S2 = layer-shuffle-standardized Frobenius gap
    of the inter-layer profile over the 3 layer pairs;
  * one decision rule: probabilistic verdict against the bootstrapped
    real-vs-real floor with seed propagation;
  * complete baselines per layer (degree-MMD, full IDGG and its terms,
    clustering-MMD, NetLSD, Portrait divergence, D-measure, control-MMD);
  * every simulated multiplex is saved as an edge list, so all analyses can
    be recomputed without the LLM cache.

Phases: target -> grid -> modelsize -> analysis (see --phase). --dry-run uses
an offline mock LLM for exact prompt/token accounting and an end-to-end test.
LLM usage is capped by --max-calls and --token-budget (free-quota planning).
"""
import os, sys, json, csv, time, argparse, datetime, faulthandler
import numpy as np
import networkx as nx
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from sfp import data, metrics as M, nulls as N, baselines as B, floor as F, classical as CL
from sfp import gabm, gabm_lazega as GL

# Nomination budgets of the GABM, shared by every E3 script through the environment:
#   SFP_HARNESS=equal  (first harness: layer edge count split evenly)  -> results/gabm_lazega
#   SFP_HARNESS=outdeg (budgets proportional to the real out-degrees)  -> results/gabm_lazega_outdeg
HARNESS = os.environ.get("SFP_HARNESS", "equal")
if HARNESS not in ("equal", "outdeg"):
    raise SystemExit(f"SFP_HARNESS must be 'equal' or 'outdeg', not {HARNESS!r}")
RESULTS = os.path.join(HERE, "results", "gabm_lazega" if HARNESS == "equal" else f"gabm_lazega_{HARNESS}")
GRAPHS = os.path.join(RESULTS, "graphs")
os.makedirs(GRAPHS, exist_ok=True)

SEED = 42
N_NULL = 200            # null draws per layer for D standardization + thresholds
N_ANCHOR = 20           # draws for null-floor and classical anchors
N_FLOOR_SPLITS = 150    # real-vs-real bootstrap splits
SEEDS = [42, 43, 44]
RICHNESS = ["none", "demographic", "rich"]
RECOMMENDER = [False, True]
ATTRS = ["status", "gender", "office", "practice", "law_school"]
LAYERS = list(GL.LAYERS)
MAIN_MODEL = "gpt-4o-mini"
MS_MODELS = ["gpt-4.1-nano", "gpt-4o-mini", "gpt-4.1"]   # all inside the free daily pools
MS_CELL = ("demographic", False)
COMPONENTS = ["S1", "S2", "S3", "S4", "S5"]
# control variants requested by the round-1 reviews (2026-09-23); results go to
# results/gabm_lazega/variants/ and never enter the main-grid analysis
VARIANT_PLAN = {
    "outdeg":    ("demographic", False, [42, 43, 44]),   # budgets proportional to the real out-degree
    "permattr":  ("demographic", False, [42, 43, 44]),   # attribute vectors deranged across identifiers
    "neutral":   ("demographic", False, [42, 43, 44]),   # neutral office / law-school labels
    "extraseed": ("demographic", True,  [45, 46]),       # main harness, two more seeds (borderline S1 cell)
}
if HARNESS == "outdeg":   # extra seeds for the verdicts within 0.05 of the threshold on this harness (review R5)
    VARIANT_PLAN = {"borderline": [("none", True, [45, 46]), ("demographic", False, [45, 46]), ("rich", False, [45, 46])]}
PERM_SEED_OFFSET = 1000   # derangement of run seed s uses seed 1000 + s


_OUT_DEGREES = None


def harness_kwargs():
    """Keyword arguments of GL.run_gabm_lazega that select the harness (see HARNESS)."""
    global _OUT_DEGREES
    if HARNESS == "equal":
        return {}
    if _OUT_DEGREES is None:
        _OUT_DEGREES = data.load_lazega_out_degrees()
    return {"budget_mode": HARNESS, "out_degrees": _OUT_DEGREES}


def log(msg):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(os.path.join(RESULTS, "run_log.txt"), "a") as fh:
        fh.write(line + "\n")


def jdump(obj, name):
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


def jload(name):
    with open(os.path.join(RESULTS, name)) as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------

def load_target():
    layers, nodes, attrs = data.load_lazega()
    for ly in layers:
        for i in nodes:
            for k, v in attrs[i].items():
                layers[ly].nodes[i][k] = str(v)
    return {ly: layers[ly] for ly in LAYERS}, list(nodes), {i: {k: str(v) for k, v in attrs[i].items()} for i in nodes}


def multiplex_gap_null_sd(layers, nodes, n=N_NULL, seed=SEED):
    v_full, _ = M.multiplex_profile_vector(layers, nodes)
    gaps = []
    for s in range(n):
        H = N.layer_shuffle_sample(layers, nodes, seed + 1 + s)
        v_h, _ = M.multiplex_profile_vector(H, nodes)
        mask = np.isfinite(v_full) & np.isfinite(v_h)
        gaps.append(float(np.sqrt(np.sum((v_full[mask] - v_h[mask]) ** 2))))
    return N.summarize(gaps)["sd"]


def build_target():
    layers, nodes, attrs = load_target()
    T = {"nodes": len(nodes), "layers": {}, "attrs": ATTRS, "n_null": N_NULL}
    null_rows = {}
    for ly, G in layers.items():
        phi = M.single_layer_functionals(G, attrs=ATTRS, seed=SEED)
        rows = N.ensemble_single(G, n_samples=N_NULL, base_seed=SEED, attrs=ATTRS)
        null_rows[ly] = rows
        sd = {k: N.summarize(v)["sd"] for k, v in rows.items()}
        t95 = {}
        for k in phi:
            if k in rows and np.isfinite(phi[k]) and np.isfinite(sd[k]) and sd[k] > 0:
                D = [abs(x - phi[k]) / sd[k] for x in rows[k] if np.isfinite(x)]
                t95[k] = float(np.percentile(D, 95)) if D else float("nan")
        cover = M.detect_communities(G, method="greedy", seed=SEED)
        T["layers"][ly] = {"edges": G.number_of_edges(), "mean_degree": 2 * G.number_of_edges() / len(nodes),
                           "phi": phi, "null_sd": sd, "t95_null": t95,
                           "ref_cover_sizes": sorted([len(c) for c in cover], reverse=True)}
    T["mx_null_sd"] = multiplex_gap_null_sd(layers, nodes)
    v, lab = M.multiplex_profile_vector(layers, nodes)
    T["mx_profile"] = dict(zip(lab, [float(x) for x in v]))
    jdump(T, "target.json")
    return layers, nodes, attrs, T, null_rows


# ---------------------------------------------------------------------------
# Profile of a simulated multiplex (same node ids as the target)
# ---------------------------------------------------------------------------

def profile(sim_layers, real_layers, nodes, T, ref_covers):
    per = {}
    for ly in LAYERS:
        G = sim_layers[ly]; phi_r = T["layers"][ly]["phi"]; sd = T["layers"][ly]["null_sd"]
        phi = M.single_layer_functionals(G, attrs=ATTRS, seed=SEED)
        D = {k: M.standardized_divergence(phi[k], phi_r[k], sd[k]) for k in phi if k in sd}
        ra = [D[f"r_a:{a}"] for a in ATTRS if np.isfinite(D.get(f"r_a:{a}", np.nan))]
        s3 = M.community_overlap_S3(G, ref_covers[ly], list(nodes), method="greedy", seed=SEED)
        per[ly] = {"phi": phi, "D": D,
                   "S1": 0.5 * (D["r_deg"] + (float(np.mean(ra)) if ra else np.nan)),
                   "S1_rdeg": D["r_deg"], "S1_ra_mean": float(np.mean(ra)) if ra else np.nan,
                   "S3": s3["S3"], "S3_nmi": s3["nmi"], "S3_omega": s3["omega"],
                   "S4": D["beta"],
                   "S5": 0.5 * (D["lambda2"] + D["R_targ"]), "S5_lambda2": D["lambda2"], "S5_R": D["R_targ"],
                   "edges": G.number_of_edges()}
    S2 = M.S2_aggregate(sim_layers, real_layers, nodes, nodes, null_sd=T["mx_null_sd"])
    agg = {c: float(np.nanmean([per[ly][c] for ly in LAYERS])) for c in ("S1", "S3", "S4", "S5")}
    agg["S2"] = S2
    return {"per_layer": per, "S": agg}


def baselines(sim_layers, real_layers):
    per = {ly: B.structural_baselines(sim_layers[ly], real_layers[ly], seed=SEED) for ly in LAYERS}
    keys = list(next(iter(per.values())).keys())
    agg = {k: float(np.nanmean([per[ly][k] for ly in LAYERS])) for k in keys}
    return {"per_layer": per, "agg": agg}


def save_graphs(sim_layers, name, gdir=None):
    out = {ly: [list(map(int, e)) for e in sim_layers[ly].edges()] for ly in LAYERS}
    with open(os.path.join(gdir or GRAPHS, name + ".json"), "w") as fh:
        json.dump(out, fh)


def load_graphs(name, nodes, gdir=None):
    with open(os.path.join(gdir or GRAPHS, name + ".json")) as fh:
        d = json.load(fh)
    out = {}
    for ly in LAYERS:
        G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from([tuple(e) for e in d[ly]]); out[ly] = G
    return out


# ---------------------------------------------------------------------------
# Sandwich anchors + bootstrapped real-vs-real floor
# ---------------------------------------------------------------------------

def anchors(real_layers, nodes, T, ref_covers, null_rows):
    out = {"null_floor": [], "classical": [], "floor_splits": []}
    # null floor: erased configuration model per layer (independent layers)
    for s in range(N_ANCHOR):
        sim = {ly: N.config_model_sample(real_layers[ly], SEED + 500 + s) for ly in LAYERS}
        for ly in LAYERS:
            sim[ly].add_nodes_from(nodes)
            for i in nodes:
                sim[ly].nodes[i].update({a: real_layers[ly].nodes[i][a] for a in ATTRS})
        out["null_floor"].append(profile(sim, real_layers, nodes, T, ref_covers))
    # classical: per-layer degree-corrected SBM fits (independent layers)
    for s in range(N_ANCHOR):
        sim = {}
        for ly in LAYERS:
            model = CL.fit_dcsbm(real_layers[ly], method="greedy", seed=SEED)
            H = CL.sample_dcsbm(model, seed=SEED + 900 + s)
            H.add_nodes_from(nodes)
            for i in nodes:
                H.nodes[i].update({a: real_layers[ly].nodes[i][a] for a in ATTRS})
            sim[ly] = H
        out["classical"].append(profile(sim, real_layers, nodes, T, ref_covers))
    # real-vs-real floor: random node halves, per component, N_FLOOR_SPLITS times
    for s in range(N_FLOOR_SPLITS):
        a, b = F.random_node_split(nodes, seed=7000 + s)
        row = {"per_layer": {}, "S": {}}
        for ly in LAYERS:
            G = real_layers[ly]; sd = T["layers"][ly]["null_sd"]
            GA, GB = G.subgraph(a).copy(), G.subgraph(b).copy()
            fA = M.single_layer_functionals(GA, attrs=ATTRS, seed=SEED)
            fB = M.single_layer_functionals(GB, attrs=ATTRS, seed=SEED)
            D = {k: M.standardized_divergence(fA[k], fB[k], sd[k]) for k in fA if k in sd}
            ra = [D[f"r_a:{x}"] for x in ATTRS if np.isfinite(D.get(f"r_a:{x}", np.nan))]
            s3a = M.community_overlap_S3(GA, ref_covers[ly], list(a), method="greedy", seed=SEED)["S3"]
            s3b = M.community_overlap_S3(GB, ref_covers[ly], list(b), method="greedy", seed=SEED)["S3"]
            row["per_layer"][ly] = {"S1": 0.5 * (D["r_deg"] + (float(np.mean(ra)) if ra else np.nan)),
                                    "S3": float(np.nanmean([s3a, s3b])), "S4": D["beta"],
                                    "S5": 0.5 * (D["lambda2"] + D["R_targ"])}
        la = {ly: real_layers[ly].subgraph(a).copy() for ly in LAYERS}
        lb = {ly: real_layers[ly].subgraph(b).copy() for ly in LAYERS}
        row["S"] = {c: float(np.nanmean([row["per_layer"][ly][c] for ly in LAYERS])) for c in ("S1", "S3", "S4", "S5")}
        row["S"]["S2"] = M.S2_aggregate(la, lb, list(a), list(b), null_sd=T["mx_null_sd"])
        out["floor_splits"].append(row)
    summ = {}
    for key in ("null_floor", "classical"):
        summ[key] = {c: float(np.nanmean([p["S"][c] for p in out[key]])) for c in COMPONENTS}
        summ[key + "_raw"] = {c: [float(p["S"][c]) for p in out[key]] for c in COMPONENTS}
        summ[key + "_per_layer_raw"] = {ly: {c: [float(p["per_layer"][ly][c]) for p in out[key]] for c in ("S1", "S3", "S4", "S5")} for ly in LAYERS}
    fl = {c: [r["S"][c] for r in out["floor_splits"]] for c in COMPONENTS}
    summ["floor"] = {c: {"median": float(np.nanmedian(v)), "q05": float(np.nanpercentile(v, 5)),
                         "q95": float(np.nanpercentile(v, 95)), "raw": [float(x) for x in v]} for c, v in fl.items()}
    summ["floor_per_layer"] = {ly: {c: [r["per_layer"][ly][c] for r in out["floor_splits"]] for c in ("S1", "S3", "S4", "S5")} for ly in LAYERS}
    jdump(summ, "sandwich.json")
    return summ


# ---------------------------------------------------------------------------
# LLM runs
# ---------------------------------------------------------------------------

class TokenLedger:
    def __init__(self, budget):
        self.budget = budget; self.path = os.path.join(RESULTS, "token_log.jsonl")
    def record(self, client, tag):
        rec = {"ts": datetime.datetime.now().isoformat(timespec="seconds"), "tag": tag, "model": client.model,
               "calls": client.calls, "cache_hits": client.cache_hits,
               "in_tokens": client.in_tokens, "out_tokens": client.out_tokens,
               "est_cost_usd_listprice": client.est_cost_usd()}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec
    def exhausted(self, client):
        return (client.in_tokens + client.out_tokens) >= self.budget


def run_one(client, real_layers, nodes, attrs, T, ref_covers, richness, rec, seed, tag):
    name = f"{richness}_{'on' if rec else 'off'}_s{seed}_{client.model}"
    path = os.path.join(GRAPHS, name + ".json")
    if os.path.exists(path):
        sim = load_graphs(name, nodes)
        for ly in LAYERS:
            for i in nodes:
                sim[ly].nodes[i].update({a: attrs[i][a] for a in ATTRS})
        meta = jload(os.path.join("graphs", name + ".meta.json")) if os.path.exists(os.path.join(GRAPHS, name + ".meta.json")) else {"completed": True, "cached": True}
        return sim, meta, name
    c0, t0 = client.calls, client.in_tokens + client.out_tokens
    sim, meta = GL.run_gabm_lazega(client, real_layers, nodes, attrs, seed=seed,
                                   persona_richness=richness, recommender=rec, **harness_kwargs())
    meta["calls_used"] = client.calls - c0; meta["tokens_used"] = client.in_tokens + client.out_tokens - t0
    if meta["completed"]:
        save_graphs(sim, name)
        with open(os.path.join(GRAPHS, name + ".meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
    return sim, meta, name


def phase_grid(client, ledger, real_layers, nodes, attrs, T, ref_covers, cells, seeds):
    for richness in RICHNESS:
        for rec in RECOMMENDER:
            cell = f"{richness}/{'on' if rec else 'off'}"
            if cells and cell not in cells:
                continue
            for seed in seeds:
                if ledger.exhausted(client):
                    log(f"token budget reached ({client.in_tokens + client.out_tokens}); stopping before {cell} s{seed}")
                    return False
                sim, meta, name = run_one(client, real_layers, nodes, attrs, T, ref_covers, richness, rec, seed, "grid")
                if not meta.get("completed", False):
                    log(f"INCOMPLETE {name}: {meta.get('abort_reason')}"); return False
                prof = profile(sim, real_layers, nodes, T, ref_covers)
                base = baselines(sim, real_layers)
                rec_row = {"name": name, "cell": cell, "richness": richness, "recommender": rec, "seed": seed,
                           "model": client.model, "profile": prof, "baselines": base, "meta": meta}
                jdump(rec_row, os.path.join("graphs", name + ".profile.json"))
                led = ledger.record(client, name)
                log(f"{name}: S1={prof['S']['S1']:.2f} S2={prof['S']['S2']:.2f} S3={prof['S']['S3']:.3f} "
                    f"S4={prof['S']['S4']:.2f} S5={prof['S']['S5']:.2f} edges={meta.get('edges')} "
                    f"prompts={meta.get('prompts')} tokens_total={led['in_tokens'] + led['out_tokens']}")
    return True


def variant_kwargs(variant, nodes, seed, out_degrees):
    kw = dict(harness_kwargs())
    if variant == "outdeg":
        kw.update({"budget_mode": "outdeg", "out_degrees": out_degrees})
    elif variant == "permattr":
        kw["attr_perm"] = GL.derangement(nodes, PERM_SEED_OFFSET + seed)
    elif variant == "neutral":
        kw["labels"] = "neutral"
    return kw


def phase_variants(client, ledger, real_layers, nodes, attrs, T, ref_covers, variants, out_degrees):
    """Control runs of VARIANT_PLAN, saved under <RESULTS>/variants/graphs. The profile
    logged here is in the identifier frame; run_e4_variants.py does the analysis."""
    gdir = os.path.join(RESULTS, "variants", "graphs"); os.makedirs(gdir, exist_ok=True)
    for variant in variants:
        plan = VARIANT_PLAN[variant]
        for richness, rec, seeds in (plan if isinstance(plan, list) else [plan]):
            for seed in seeds:
                name = f"{variant}_{richness}_{'on' if rec else 'off'}_s{seed}_{client.model}"
                if os.path.exists(os.path.join(gdir, name + ".json")):
                    log(f"{name}: already saved, skipped"); continue
                if ledger.exhausted(client):
                    log(f"token budget reached ({client.in_tokens + client.out_tokens}); stopping before {name}")
                    return False
                c0, t0 = client.calls, client.in_tokens + client.out_tokens
                sim, meta = GL.run_gabm_lazega(client, real_layers, nodes, attrs, seed=seed, persona_richness=richness,
                                               recommender=rec, **variant_kwargs(variant, nodes, seed, out_degrees))
                meta.update({"variant": variant, "calls_used": client.calls - c0,
                             "tokens_used": client.in_tokens + client.out_tokens - t0})
                if not meta["completed"]:
                    log(f"INCOMPLETE {name}: {meta.get('abort_reason')}"); return False
                save_graphs(sim, name, gdir)
                with open(os.path.join(gdir, name + ".meta.json"), "w") as fh:
                    json.dump(meta, fh, indent=1)
                prof = profile(sim, real_layers, nodes, T, ref_covers)
                led = ledger.record(client, name)
                log(f"{name}: S1={prof['S']['S1']:.2f} S2={prof['S']['S2']:.2f} S3={prof['S']['S3']:.3f} "
                    f"S4={prof['S']['S4']:.2f} S5={prof['S']['S5']:.2f} edges={meta['edges']} prompts={meta['prompts']} "
                    f"calls={meta['calls_used']} tokens={meta['tokens_used']} tokens_total={led['in_tokens'] + led['out_tokens']}")
    return True


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def load_runs():
    runs = []
    for fn in sorted(os.listdir(GRAPHS)):
        if fn.endswith(".profile.json"):
            runs.append(jload(os.path.join("graphs", fn)))
    return runs


def irwin_hall_mean_quantile(s, q):
    """Quantile q of the mean of s i.i.d. Uniform(0,1) variables (Irwin-Hall / s)."""
    from math import comb, factorial, floor
    from scipy.optimize import brentq
    def cdf_sum(x):
        if x <= 0: return 0.0
        if x >= s: return 1.0
        return sum((-1) ** k * comb(s, k) * (x - k) ** s for k in range(int(floor(x)) + 1)) / factorial(s)
    return brentq(lambda m: cdf_sum(m * s) - q, 0.0, 1.0)


def verdicts(values_by_seed, floor_raw, null_raw=None):
    """Decision rule (revised 2026-09-22 after the methodology review).

    Under the hypothesis H0 that a simulator run is exchangeable with a
    real-vs-real floor draw, each per-seed FAIL confidence
    c_r = P_b(v_r > f_b) is approximately Uniform(0,1), so the mean over s
    seeds, c_bar, follows the Irwin-Hall/s law. We reject H0 in the direction
    "worse than measurement noise" at size 0.05 when c_bar >= u95(s), the 0.95
    quantile of that law (0.777 for s = 3):
      FAIL         : c_bar >= u95(s)
      PASS         : c_bar <  u95(s) and no single seed has c_r >= 0.95
                     (consistent with a real sample; flagged "below_noise"
                     when c_bar <= u05(s), i.e. closer than two real halves)
      INCONCLUSIVE : c_bar <  u95(s) but at least one seed has c_r >= 0.95
                     (seed disagreement)
    """
    fl = np.array([x for x in floor_raw if np.isfinite(x)])
    vals = np.array([v for v in values_by_seed if np.isfinite(v)])
    if len(fl) == 0 or len(vals) == 0:
        return {"c": float("nan"), "verdict": "n/a"}
    c_r = [float((v > fl).mean()) for v in vals]
    s_ = len(c_r); cbar = float(np.mean(c_r))
    u95 = irwin_hall_mean_quantile(s_, 0.95); u05 = irwin_hall_mean_quantile(s_, 0.05)
    # null-beating condition: d_r = P(v_r < null draw), "better than degree-preserving randomness"
    d_r = None; dbar = float("nan"); beats_null = None
    if null_raw is not None:
        nl = np.array([x for x in null_raw if np.isfinite(x)])
        if len(nl) > 0:
            d_r = [float((v < nl).mean()) for v in vals]; dbar = float(np.mean(d_r)); beats_null = bool(dbar >= u95)
    if cbar >= u95:
        verdict = "FAIL"                       # worse than measurement noise
    elif max(c_r) >= 0.95:
        verdict = "INCONCLUSIVE"               # seed disagreement
    elif beats_null is False:
        verdict = "INCONCLUSIVE"               # within the floor but not distinguishable from the null: no resolution on this axis
    else:
        verdict = "PASS"
    return {"c": cbar, "c_per_seed": c_r, "n_seeds": s_, "u95": float(u95), "u05": float(u05),
            "d_null": dbar, "d_per_seed": d_r, "beats_null": beats_null,
            "verdict": verdict, "below_noise": bool(cbar <= u05),
            "verdict_floor_only": "FAIL" if cbar >= u95 else ("INCONCLUSIVE" if max(c_r) >= 0.95 else "PASS"),
            "verdict_old_rule": "FAIL" if cbar >= 0.95 else ("PASS" if cbar <= 0.05 else "INCONCLUSIVE")}


def two_way_anova(cells_vals):
    """Balanced two-way ANOVA (persona richness x recommender, seeds as replicates).
    cells_vals: {(richness, rec): [values]}. Returns F and p for A, B, AxB."""
    from scipy import stats as st
    A = sorted({k[0] for k in cells_vals}, key=lambda x: ["none", "demographic", "rich"].index(x))
    Bv = sorted({k[1] for k in cells_vals})
    n = min(len(v) for v in cells_vals.values())
    Y = np.array([[cells_vals[(a, b)][:n] for b in Bv] for a in A], dtype=float)   # a x b x n
    if not np.all(np.isfinite(Y)):
        return {"note": "non-finite values"}
    gm = Y.mean(); a, b = len(A), len(Bv)
    ss_a = b * n * ((Y.mean(axis=(1, 2)) - gm) ** 2).sum()
    ss_b = a * n * ((Y.mean(axis=(0, 2)) - gm) ** 2).sum()
    cell = Y.mean(axis=2)
    ss_ab = n * ((cell - Y.mean(axis=(1, 2))[:, None] - Y.mean(axis=(0, 2))[None, :] + gm) ** 2).sum()
    ss_e = ((Y - cell[:, :, None]) ** 2).sum()
    df_a, df_b, df_ab, df_e = a - 1, b - 1, (a - 1) * (b - 1), a * b * (n - 1)
    out = {}
    for name, ss, df in (("richness", ss_a, df_a), ("recommender", ss_b, df_b), ("interaction", ss_ab, df_ab)):
        F = (ss / df) / (ss_e / df_e) if ss_e > 0 else float("inf")
        out[name] = {"F": float(F), "p": float(1 - st.f.cdf(F, df, df_e)), "df": [df, df_e],
                     "eta2_partial": float(ss / (ss + ss_e)) if (ss + ss_e) > 0 else float("nan")}
    return out


def phase_analysis():
    runs = load_runs(); sand = jload("sandwich.json"); T = jload("target.json")
    main = [r for r in runs if r["model"] == MAIN_MODEL]
    # profiles.csv (aggregated) + per-layer csv
    with open(os.path.join(RESULTS, "profiles.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        bkeys = list(main[0]["baselines"]["agg"].keys()) if main else []
        w.writerow(["cell", "richness", "recommender", "seed", "model"] + COMPONENTS + bkeys + [f"edges_{ly}" for ly in LAYERS] + ["prompts"])
        for r in runs:
            w.writerow([r["cell"], r["richness"], r["recommender"], r["seed"], r["model"]]
                       + [r["profile"]["S"][c] for c in COMPONENTS] + [r["baselines"]["agg"][k] for k in bkeys]
                       + [r["profile"]["per_layer"][ly]["edges"] for ly in LAYERS] + [r["meta"].get("prompts")])
    with open(os.path.join(RESULTS, "profiles_per_layer.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "seed", "model", "layer", "S1", "S1_rdeg", "S1_ra_mean", "S3", "S3_nmi", "S3_omega", "S4", "S5", "S5_lambda2", "S5_R", "edges"]
                   + [f"D_{k}" for k in ["r_deg", "beta", "lambda2", "R_targ", "R_rand", "pc"] + [f"r_a:{a}" for a in ATTRS]])
        for r in runs:
            for ly in LAYERS:
                p = r["profile"]["per_layer"][ly]
                w.writerow([r["cell"], r["seed"], r["model"], ly] + [p[k] for k in ("S1", "S1_rdeg", "S1_ra_mean", "S3", "S3_nmi", "S3_omega", "S4", "S5", "S5_lambda2", "S5_R", "edges")]
                           + [p["D"].get(k) for k in ["r_deg", "beta", "lambda2", "R_targ", "R_rand", "pc"] + [f"r_a:{a}" for a in ATTRS]])
    # verdicts per cell (main model), seed-propagated against the bootstrapped floor
    cells = {}
    for r in main:
        cells.setdefault(r["cell"], []).append(r)
    V = {"floor": {c: {k: sand["floor"][c][k] for k in ("median", "q05", "q95")} for c in COMPONENTS},
         "null_floor": sand["null_floor"], "classical": sand["classical"], "cells": {}}
    nraw = sand.get("null_floor_raw", {})
    for cell, rs in cells.items():
        V["cells"][cell] = {}
        for c in COMPONENTS:
            vals = [r["profile"]["S"][c] for r in rs]
            v = verdicts(vals, sand["floor"][c]["raw"], nraw.get(c))
            v.update({"mean": float(np.nanmean(vals)), "values": vals})
            V["cells"][cell][c] = v
        # per-layer verdicts (S1, S3, S4, S5), floor and null per layer
        V["cells"][cell]["per_layer"] = {}
        for ly in LAYERS:
            V["cells"][cell]["per_layer"][ly] = {}
            for c in ("S1", "S3", "S4", "S5"):
                vals = [r["profile"]["per_layer"][ly][c] for r in rs]
                v = verdicts(vals, sand["floor_per_layer"][ly][c], sand.get("null_floor_per_layer_raw", {}).get(ly, {}).get(c))
                v.update({"mean": float(np.nanmean(vals))}); V["cells"][cell]["per_layer"][ly][c] = v
    # the anchors judged by the same rule (each draw as a "seed")
    V["anchor_verdicts"] = {}
    for key in ("null_floor_raw", "classical_raw"):
        if key in sand:
            V["anchor_verdicts"][key.replace("_raw", "")] = {c: verdicts(sand[key][c][:3], sand["floor"][c]["raw"], nraw.get(c)) | {"c_all_draws": float(np.mean([(x > np.array(sand["floor"][c]["raw"])).mean() for x in sand[key][c]]))} for c in COMPONENTS}
    # model-size
    ms = {}
    for r in runs:
        if (r["richness"], r["recommender"]) == MS_CELL:
            ms.setdefault(r["model"], []).append(r)
    V["model_size"] = {m: {c: {"mean": float(np.nanmean([r["profile"]["S"][c] for r in rs])),
                              "values": [r["profile"]["S"][c] for r in rs],
                              **verdicts([r["profile"]["S"][c] for r in rs], sand["floor"][c]["raw"], nraw.get(c))} for c in COMPONENTS}
                       for m, rs in ms.items()}
    # ablations (seed-level): persona richness -> S1 (proper), recommender -> S3 (proper)
    def spearman(xs, ys):
        m = np.isfinite(xs) & np.isfinite(ys)
        return stats.spearmanr(xs[m], ys[m]) if m.sum() >= 3 else (np.nan, np.nan)
    rank = {"none": 0, "demographic": 1, "rich": 2}
    x = np.array([rank[r["richness"]] for r in main], float)
    V["ablations"] = {}
    for c in COMPONENTS:
        y = np.array([r["profile"]["S"][c] for r in main], float)
        rho, p = spearman(x, y)
        V["ablations"][f"richness_vs_{c}"] = {"spearman_rho": float(rho), "p": float(p),
                                             "mean_by_level": {lv: float(np.nanmean([r["profile"]["S"][c] for r in main if r["richness"] == lv])) for lv in RICHNESS}}
        pairs = []
        for r in main:
            if r["recommender"]:
                mate = [q for q in main if q["richness"] == r["richness"] and q["seed"] == r["seed"] and not q["recommender"]]
                if mate:
                    pairs.append((mate[0]["profile"]["S"][c], r["profile"]["S"][c]))
        if len(pairs) >= 3:
            off, on = np.array(pairs).T
            tt = stats.ttest_rel(on, off); wl = stats.wilcoxon(on, off) if np.any(on != off) else None
            V["ablations"][f"recommender_vs_{c}"] = {"n_pairs": len(pairs), "mean_off": float(off.mean()), "mean_on": float(on.mean()),
                                                     "paired_t_p": float(tt.pvalue), "wilcoxon_p": float(wl.pvalue) if wl else float("nan")}
    # two-way ANOVA per component (richness x recommender, seeds as replicates)
    V["anova"] = {}
    for c in COMPONENTS:
        cv = {}
        for r in main:
            cv.setdefault((r["richness"], r["recommender"]), []).append(r["profile"]["S"][c])
        if len(cv) == 6:
            V["anova"][c] = two_way_anova(cv)
    # concordance of baselines with each SFP component over the 6 cell means
    if len(cells) >= 3:
        cell_names = list(cells.keys())
        V["concordance"] = {}
        bkeys = list(main[0]["baselines"]["agg"].keys())
        for c in COMPONENTS:
            sfp = np.array([np.nanmean([r["profile"]["S"][c] for r in cells[k]]) for k in cell_names])
            V["concordance"][c] = {}
            for bk in bkeys:
                bv = np.array([np.nanmean([r["baselines"]["agg"][bk] for r in cells[k]]) for k in cell_names])
                m = np.isfinite(sfp) & np.isfinite(bv)
                if m.sum() >= 3 and np.std(bv[m]) > 0 and np.std(sfp[m]) > 0:
                    tau, p = stats.kendalltau(bv[m], sfp[m])
                    V["concordance"][c][bk] = {"tau": float(tau), "p": float(p)}
        n_tests = sum(len(d) for d in V["concordance"].values())
        sig = [(c, bk, d[bk]["tau"], d[bk]["p"]) for c, d in V["concordance"].items() for bk in d if d[bk]["p"] < 0.05]
        V["concordance_summary"] = {"n_tests": n_tests, "bonferroni_alpha": 0.05 / max(n_tests, 1),
                                    "significant_at_0.05": [{"component": c, "baseline": bk, "tau": t, "p": p} for c, bk, t, p in sig],
                                    "significant_after_bonferroni": [{"component": c, "baseline": bk, "tau": t, "p": p} for c, bk, t, p in sig if p < 0.05 / max(n_tests, 1)]}
    jdump(V, "verdicts.json")
    log(f"analysis: {len(runs)} runs, {len(cells)} main cells; verdicts.json written")
    return V


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "target", "grid", "modelsize", "analysis", "variants"])
    ap.add_argument("--variants", default=",".join(VARIANT_PLAN), help="subset of VARIANT_PLAN for --phase variants")
    ap.add_argument("--dry-run", action="store_true", help="offline mock LLM; exact prompt/token accounting")
    ap.add_argument("--max-calls", type=int, default=25000)
    ap.add_argument("--token-budget", type=int, default=7_500_000, help="stop launching runs past this many tokens (this process)")
    ap.add_argument("--cells", default="", help="comma-separated subset, e.g. none/off,rich/on")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--models", default=",".join(MS_MODELS), help="model-size models (main model's runs come from the grid)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cells = [c for c in args.cells.split(",") if c]; seeds = [int(s) for s in args.seeds.split(",") if s]
    if args.dry_run:      # keep mock outputs apart from the real results
        global RESULTS, GRAPHS
        RESULTS = RESULTS.rstrip(os.sep) + "_dryrun" if HARNESS == "equal" else RESULTS.replace("gabm_lazega_", "gabm_lazega_dryrun_")
        GRAPHS = os.path.join(RESULTS, "graphs")
        os.makedirs(GRAPHS, exist_ok=True)
    log(f"== run_e4_lazega phase={args.phase} dry_run={args.dry_run} results={RESULTS} ==")
    # watchdog: if any single step takes longer than 20 min, dump all thread stacks to stderr (diagnosis only)
    faulthandler.dump_traceback_later(1200, repeat=True, file=sys.stderr)

    if args.phase in ("all", "target") or not os.path.exists(os.path.join(RESULTS, "target.json")):
        log("building target, nulls, thresholds")
        real_layers, nodes, attrs, T, null_rows = build_target()
        ref_covers = {ly: M.detect_communities(real_layers[ly], method="greedy", seed=SEED) for ly in LAYERS}
        log("sandwich anchors + floor bootstrap")
        anchors(real_layers, nodes, T, ref_covers, null_rows)
    else:
        real_layers, nodes, attrs = load_target(); T = jload("target.json")
        ref_covers = {ly: M.detect_communities(real_layers[ly], method="greedy", seed=SEED) for ly in LAYERS}
    if args.phase == "target":
        return

    def make_client(model):
        if args.dry_run:
            return GL.MockClient(model=model, seed=SEED)
        c = gabm.LLMClient(model=model, max_calls=args.max_calls)
        c.complete_many.__func__.__defaults__ = (120, args.workers)   # max_tokens, max_workers
        return c

    ledger = TokenLedger(args.token_budget)
    if args.phase == "variants":
        client = make_client(MAIN_MODEL)
        ok = phase_variants(client, ledger, real_layers, nodes, attrs, T, ref_covers,
                            [v for v in args.variants.split(",") if v], data.load_lazega_out_degrees())
        log(f"variants done={ok}; calls={client.calls} in={client.in_tokens} out={client.out_tokens}")
        return
    if args.phase in ("all", "grid"):
        client = make_client(MAIN_MODEL)
        ok = phase_grid(client, ledger, real_layers, nodes, attrs, T, ref_covers, cells, seeds)
        log(f"grid done={ok}; calls={client.calls} in={client.in_tokens} out={client.out_tokens}")
    if args.phase in ("all", "modelsize"):
        for m in [x for x in args.models.split(",") if x and x != MAIN_MODEL]:
            client = make_client(m)
            for seed in seeds:
                if ledger.exhausted(client):
                    log(f"token budget reached for {m}; stopping"); break
                sim, meta, name = run_one(client, real_layers, nodes, attrs, T, ref_covers, MS_CELL[0], MS_CELL[1], seed, "modelsize")
                if not meta.get("completed", False):
                    log(f"INCOMPLETE {name}: {meta.get('abort_reason')}"); break
                prof = profile(sim, real_layers, nodes, T, ref_covers); base = baselines(sim, real_layers)
                jdump({"name": name, "cell": f"{MS_CELL[0]}/{'on' if MS_CELL[1] else 'off'}", "richness": MS_CELL[0],
                       "recommender": MS_CELL[1], "seed": seed, "model": m, "profile": prof, "baselines": base, "meta": meta},
                      os.path.join("graphs", name + ".profile.json"))
                led = ledger.record(client, name)
                log(f"{name}: S1={prof['S']['S1']:.2f} S3={prof['S']['S3']:.3f} tokens_total={led['in_tokens'] + led['out_tokens']}")
    if args.phase in ("all", "analysis"):
        phase_analysis()


if __name__ == "__main__":
    main()
