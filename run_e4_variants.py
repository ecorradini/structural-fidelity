#!/usr/bin/env python3
"""run_e4_variants.py -- analysis of the control runs requested by the round-1 reviews
(2026-09-23). Reads results/gabm_lazega/variants/graphs (written by
run_e4_lazega.py --phase variants); LLM-free.

 1. OUT-DEGREE BUDGETS (R1(d), R2 W1, DA C1): each agent's per-layer budget is
    proportional to its real out-degree in the directed survey data, scaled so the
    layer's edge count is still matched. Profile and verdicts, simulated degree
    spread, the same harness driven by the random and by the attribute-similarity
    nominator (LLM-free anchors), and the configuration-model control on the
    simulated degree sequences (as in run_e4_controls.py).
 2. ATTRIBUTE PERMUTATION (R2 W5, DA M7): agents are shown deranged attribute
    vectors. Scored in the DISPLAYED frame (graph relabelled so that every node
    carries the attributes its agent showed; the frame in which an attribute-driven
    agent should look like the main demographic/off cell) and in the IDENTIFIER
    frame (attributes of the id, which the agent never saw; homophily there, or
    excess edge overlap with the real layers, would be recall of the firm by id).
 3. NEUTRAL LABELS (DA M7): office names replaced by "Office A/B/C".
 4. EXTRA SEEDS 45-46 for demographic/on (R5): five-seed verdict with u95(5).
Every verdict uses the main floor, null and rule (run_e4_lazega.verdicts).
Output: results/gabm_lazega/variants.json
"""
import os, sys, json, glob, signal
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import data, metrics as M, nulls as N, gabm_lazega as GL

if "--dry-run" in sys.argv:   # end-to-end test on the mock runs of run_e4_lazega.py --dry-run
    E4.RESULTS = E4.RESULTS + "_dryrun" if E4.HARNESS == "equal" else E4.RESULTS.replace("gabm_lazega_", "gabm_lazega_dryrun_")
    E4.GRAPHS = os.path.join(E4.RESULTS, "graphs")
VDIR = os.path.join(E4.RESULTS, "variants", "graphs")
MODEL = E4.MAIN_MODEL
COMP = E4.COMPONENTS


class Timeout(Exception):
    pass


def _alarm(sig, frm):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)

real_layers, nodes, attrs = E4.load_target(); nodes = list(nodes)
T = E4.jload("target.json"); SW = E4.jload("sandwich.json")
ref_covers = {ly: M.detect_communities(real_layers[ly], method="greedy", seed=E4.SEED) for ly in E4.LAYERS}
out_degrees = data.load_lazega_out_degrees()
in_degrees = data.load_lazega_out_degrees("in")


def attach(sim):
    for ly in E4.LAYERS:
        sim[ly].add_nodes_from(nodes)
        for i in nodes:
            sim[ly].nodes[i].update({a: attrs[i][a] for a in E4.ATTRS})
    return sim


def relabel(sim, perm):
    """Node i -> perm[i]: each node then carries the attributes its agent was shown."""
    return attach({ly: nx.relabel_nodes(sim[ly], perm, copy=True) for ly in E4.LAYERS})


def jacc(G, H):
    a = {frozenset(e) for e in G.edges()}; b = {frozenset(e) for e in H.edges()}
    return len(a & b) / len(a | b) if (a | b) else float("nan")


def degree_stats(G):
    d = np.array([G.degree(i) for i in nodes], float)
    return {"k_min": int(d.min()), "k_max": int(d.max()), "k_sd": float(d.std())}


def summarize_run(sim):
    prof = E4.profile(sim, real_layers, nodes, T, ref_covers)
    return {"S": prof["S"],
            "per_layer": {ly: {k: prof["per_layer"][ly][k] for k in ("S1", "S1_rdeg", "S1_ra_mean", "S3", "S4", "S5", "S5_lambda2", "S5_R", "edges")}
                          | {"r_a": {a: prof["per_layer"][ly]["phi"].get(f"r_a:{a}") for a in E4.ATTRS},
                             "D_r_a": {a: prof["per_layer"][ly]["D"].get(f"r_a:{a}") for a in E4.ATTRS}}
                          for ly in E4.LAYERS},
            "degree": {ly: degree_stats(sim[ly]) for ly in E4.LAYERS},
            "jaccard_real": {ly: jacc(sim[ly], real_layers[ly]) for ly in E4.LAYERS}}


def top_partner_share(x, k=15):
    """Expected share of partners among the k most nominated, ties at the cut broken
    uniformly at random (node ids are ordered partners first, so any fixed tie-breaking
    would be biased)."""
    x = np.asarray(x, float); partner = np.array([attrs[i]["status"] == "1" for i in nodes], float)
    t = np.sort(x)[::-1][k - 1]
    above, tied = x > t, x == t
    return float((partner[above].sum() + (k - above.sum()) * partner[tied].mean()) / k)


def in_nominations(sim, seed):
    """Under out-degree budgets each agent's own nominations are fixed, so degree minus
    budget is the number of nominations it received (up to simultaneous mutual picks):
    the part of the degree sequence the nominators chose. Spread, correlation with the
    real in-degree, and share of partners among the 15 most nominated."""
    B = GL.choice_budgets(real_layers, nodes, seed, mode="outdeg", out_degrees=out_degrees)
    res = {}
    for ly in E4.LAYERS:
        x = np.array([sim[ly].degree(i) - B[ly][i] for i in nodes], float)
        r = np.array([in_degrees[ly][i] for i in nodes], float)
        res[ly] = {"sd": float(x.std()), "corr_real_in": float(np.corrcoef(x, r)[0, 1]), "partner_share_top15": top_partner_share(x)}
    return res


def mean_in_nominations(runs):
    return {ly: {k: float(np.mean([r["in_nominations"][ly][k] for r in runs])) for k in ("sd", "corr_real_in", "partner_share_top15")} for ly in E4.LAYERS}


def cell_verdicts(runs):
    """Per-component verdicts over the seeds of `runs` (list of summarize_run dicts)."""
    res = {}
    for c in COMP:
        vals = [r["S"][c] for r in runs]
        res[c] = {"mean": float(np.nanmean(vals)), "values": vals,
                  **E4.verdicts(vals, SW["floor"][c]["raw"], SW.get("null_floor_raw", {}).get(c))}
    return res


def cell_means(runs):
    """Seed means of degree stats, per-layer r_a and Jaccard."""
    return {"degree": {ly: {k: float(np.mean([r["degree"][ly][k] for r in runs])) for k in ("k_min", "k_max", "k_sd")} for ly in E4.LAYERS},
            "jaccard_real": {ly: float(np.mean([r["jaccard_real"][ly] for r in runs])) for ly in E4.LAYERS},
            "r_a": {ly: {a: float(np.nanmean([r["per_layer"][ly]["r_a"][a] for r in runs])) for a in E4.ATTRS} for ly in E4.LAYERS},
            "S5_parts": {ly: {k: float(np.mean([r["per_layer"][ly][k] for r in runs])) for k in ("S5_lambda2", "S5_R")} for ly in E4.LAYERS}}


def load_variant(variant):
    rows = []
    for mf in sorted(glob.glob(os.path.join(VDIR, f"{variant}_*_{MODEL}.meta.json"))):
        name = os.path.basename(mf)[:-len(".meta.json")]
        meta = json.load(open(mf))
        sim = attach(E4.load_graphs(name, nodes, VDIR))
        rows.append({"name": name, "seed": meta["seed"], "meta": meta, "sim": sim})
    return rows


def base_runs(cell):
    """Main-grid runs of `cell` (reference model), re-summarized from the saved graphs."""
    rows = []
    for r in E4.load_runs():
        if r["model"] == MODEL and r["cell"] == cell:
            rows.append({"seed": r["seed"], **summarize_run(attach(E4.load_graphs(r["name"], nodes)))})
    return sorted(rows, key=lambda r: r["seed"])


def anchor_runs(client_factory, label, seeds=(42, 43, 44), **kw):
    rows = []
    for seed in seeds:
        signal.alarm(300)
        try:
            sim, meta = GL.run_gabm_lazega(client_factory(seed), real_layers, nodes, attrs, seed=seed,
                                           persona_richness="demographic", recommender=False, **kw)
            row = {"seed": seed, "edges": meta["edges"], **summarize_run(attach(sim))}
            if kw.get("budget_mode") == "outdeg":
                row["in_nominations"] = in_nominations(sim, seed)
            rows.append(row)
        except Timeout:
            print(f"{label} s{seed}: TIMEOUT", flush=True)
        finally:
            signal.alarm(0)
    return rows


def degree_sequence_control(sim, n_draws=20):
    """D_lambda2 and D_R of erased configuration-model graphs with the SIMULATED degrees."""
    res = {}
    for ly in E4.LAYERS:
        sd = T["layers"][ly]["null_sd"]; phi_r = T["layers"][ly]["phi"]; lam, rob = [], []
        for b in range(n_draws):
            C = N.config_model_sample(sim[ly], 5000 + b); C.add_nodes_from(nodes)
            lam.append(M.standardized_divergence(M.algebraic_connectivity(C, seed=E4.SEED), phi_r["lambda2"], sd["lambda2"]))
            rob.append(M.standardized_divergence(M.robustness_index(C, "targeted"), phi_r["R_targ"], sd["R_targ"]))
        res[ly] = {"D_lambda2_config": float(np.nanmean(lam)), "D_R_config": float(np.nanmean(rob))}
    return res


def fmt(v):
    return " ".join(f"{c}={v[c]['mean']:.2f}:{v[c]['verdict'][:4]}(c={v[c]['c']:.2f})" for c in COMP)


out = {"model": MODEL, "harness": E4.HARNESS, "plan": {k: (v if isinstance(v, list) else [v]) for k, v in E4.VARIANT_PLAN.items()},
       "target": {"degree": {ly: degree_stats(real_layers[ly]) for ly in E4.LAYERS},
                  "r_a": {ly: {a: T["layers"][ly]["phi"].get(f"r_a:{a}") for a in E4.ATTRS} for ly in E4.LAYERS},
                  "out_degree": {ly: {"min": min(v.values()), "max": max(v.values()), "sd": float(np.std(list(v.values()))),
                                      "arcs": int(sum(v.values()))} for ly, v in out_degrees.items()},
                  "in_degree": {ly: {"sd": float(np.std([v[i] for i in nodes])), "partner_share_top15": top_partner_share([v[i] for i in nodes])}
                                for ly, v in in_degrees.items()}},
       "u95": {s: float(E4.irwin_hall_mean_quantile(s, 0.95)) for s in (3, 5)}}

# ---- reference: main-grid cells (seeds 42-44) ------------------------------------
base = {cell: base_runs(cell) for cell in ("demographic/off", "demographic/on")}
out["base"] = {cell: {"verdicts": cell_verdicts(rs), **cell_means(rs), "runs": rs} for cell, rs in base.items()}
for cell in base:
    print(f"base {cell}: {fmt(out['base'][cell]['verdicts'])}", flush=True)

# ---- 1. out-degree budgets --------------------------------------------------------
rows = load_variant("outdeg")
if rows:
    runs = []
    for r in rows:
        s = summarize_run(r["sim"]); s.update({"seed": r["seed"], "name": r["name"], "budget_summary": r["meta"].get("budget_summary"),
                                              "degree_sequence_control": degree_sequence_control(r["sim"]),
                                              "in_nominations": in_nominations(r["sim"], r["seed"])})
        runs.append(s)
    kw = {"budget_mode": "outdeg", "out_degrees": out_degrees}
    rnd = anchor_runs(lambda s: GL.MockClient(model="random", seed=s), "random/outdeg", **kw)
    simc = anchor_runs(lambda s: GL.SimilarityClient(attrs, "demographic", seed=s), "similarity/outdeg", **kw)
    out["outdeg"] = {"verdicts": cell_verdicts(runs), **cell_means(runs), "runs": runs, "in_nominations": mean_in_nominations(runs),
                     "anchors": {"random": {"verdicts": cell_verdicts(rnd), **cell_means(rnd), "in_nominations": mean_in_nominations(rnd), "n_runs": len(rnd)} if rnd else None,
                                 "similarity": {"verdicts": cell_verdicts(simc), **cell_means(simc), "in_nominations": mean_in_nominations(simc), "n_runs": len(simc)} if simc else None},
                     "degree_sequence_control": {ly: {k: float(np.mean([r["degree_sequence_control"][ly][k] for r in runs]))
                                                      for k in ("D_lambda2_config", "D_R_config")} for ly in E4.LAYERS}}
    print(f"outdeg LLM        : {fmt(out['outdeg']['verdicts'])}", flush=True)
    if rnd: print(f"outdeg random     : {fmt(out['outdeg']['anchors']['random']['verdicts'])}", flush=True)
    if simc: print(f"outdeg similarity : {fmt(out['outdeg']['anchors']['similarity']['verdicts'])}", flush=True)
    for ly in E4.LAYERS:
        d = out["outdeg"]["degree"][ly]; t = out["target"]["degree"][ly]; b = out["base"]["demographic/off"]["degree"][ly]
        print(f"   {ly:10s} k_min/k_max/k_sd  target {t['k_min']}/{t['k_max']}/{t['k_sd']:.1f}  equal {b['k_min']:.0f}/{b['k_max']:.0f}/{b['k_sd']:.1f}"
              f"  outdeg {d['k_min']:.0f}/{d['k_max']:.0f}/{d['k_sd']:.1f}  | D_lam2 sim {out['outdeg']['S5_parts'][ly]['S5_lambda2']:.1f}"
              f" config {out['outdeg']['degree_sequence_control'][ly]['D_lambda2_config']:.1f}", flush=True)
    for ly in E4.LAYERS:
        print(f"   {ly:10s} nominations received: sd target {out['target']['in_degree'][ly]['sd']:.1f}  " + "  ".join(
              f"{lab} {d['in_nominations'][ly]['sd']:.1f} (corr real {d['in_nominations'][ly]['corr_real_in']:.2f}, partners top15 {d['in_nominations'][ly]['partner_share_top15']:.2f})"
              for lab, d in (("LLM", out["outdeg"]), ("random", out["outdeg"]["anchors"]["random"]), ("similarity", out["outdeg"]["anchors"]["similarity"])) if d), flush=True)

# ---- 2. attribute permutation -----------------------------------------------------
rows = load_variant("permattr")
if rows:
    disp, ident = [], []
    for r in rows:
        perm = {int(k): int(v) for k, v in r["meta"]["attr_perm"].items()}
        s = summarize_run(r["sim"]); s.update({"seed": r["seed"], "name": r["name"]}); ident.append(s)
        s = summarize_run(relabel(r["sim"], perm)); s.update({"seed": r["seed"], "name": r["name"]}); disp.append(s)
    out["permattr"] = {"displayed": {"verdicts": cell_verdicts(disp), **cell_means(disp), "runs": disp},
                       "identifier": {"verdicts": cell_verdicts(ident), **cell_means(ident), "runs": ident}}
    print(f"permattr displayed : {fmt(out['permattr']['displayed']['verdicts'])}", flush=True)
    print(f"permattr identifier: {fmt(out['permattr']['identifier']['verdicts'])}", flush=True)
    for ly in E4.LAYERS:
        print(f"   {ly:10s} Jaccard real: base {out['base']['demographic/off']['jaccard_real'][ly]:.3f}  displayed "
              f"{out['permattr']['displayed']['jaccard_real'][ly]:.3f}  identifier {out['permattr']['identifier']['jaccard_real'][ly]:.3f}", flush=True)

# ---- 3. neutral labels --------------------------------------------------------------
rows = load_variant("neutral")
if rows:
    runs = []
    for r in rows:
        s = summarize_run(r["sim"]); s.update({"seed": r["seed"], "name": r["name"]}); runs.append(s)
    out["neutral"] = {"verdicts": cell_verdicts(runs), **cell_means(runs), "runs": runs}
    print(f"neutral labels     : {fmt(out['neutral']['verdicts'])}", flush=True)
    for ly in E4.LAYERS:
        print(f"   {ly:10s} Jaccard real: base {out['base']['demographic/off']['jaccard_real'][ly]:.3f}  neutral {out['neutral']['jaccard_real'][ly]:.3f}"
              f"  | r_office base {out['base']['demographic/off']['r_a'][ly]['office']:.2f} neutral {out['neutral']['r_a'][ly]['office']:.2f}"
              f" target {out['target']['r_a'][ly]['office']:.2f}", flush=True)

# ---- 4. extra seeds for demographic/on --------------------------------------------
rows = load_variant("extraseed")
if rows:
    extra = []
    for r in rows:
        s = summarize_run(r["sim"]); s.update({"seed": r["seed"], "name": r["name"]}); extra.append(s)
    five = sorted(base["demographic/on"] + extra, key=lambda r: r["seed"])
    out["extraseed"] = {"seeds": [r["seed"] for r in five], "verdicts_5": cell_verdicts(five),
                        "verdicts_new_only": cell_verdicts(extra), "runs_new": extra}
    print(f"demographic/on, 5 seeds: {fmt(out['extraseed']['verdicts_5'])}", flush=True)
    print(f"   S1 c_r per seed {[round(x, 2) for x in out['extraseed']['verdicts_5']['S1']['c_per_seed']]}"
          f"  c_bar={out['extraseed']['verdicts_5']['S1']['c']:.3f} vs u95(5)={out['u95'][5]:.3f}", flush=True)

# ---- 5. extra seeds for the borderline verdicts of this harness (review R5) ------------
rows = load_variant("borderline")
if rows:
    out["borderline"] = {}; by_cell = {}
    for r in rows:
        by_cell.setdefault(f"{r['meta']['persona_richness']}/{'on' if r['meta']['recommender'] else 'off'}", []).append(r)
    for cell, rs in sorted(by_cell.items()):
        extra = []
        for r in rs:
            s = summarize_run(r["sim"]); s.update({"seed": r["seed"], "name": r["name"]}); extra.append(s)
        allr = sorted(base_runs(cell) + extra, key=lambda r: r["seed"])
        out["borderline"][cell] = {"seeds": [r["seed"] for r in allr], "verdicts_all": cell_verdicts(allr),
                                   "verdicts_new_only": cell_verdicts(extra), "runs_new": extra}
        print(f"{cell}, seeds {out['borderline'][cell]['seeds']}: {fmt(out['borderline'][cell]['verdicts_all'])}", flush=True)

E4.jdump(out, "variants.json")
print("variants.json written", flush=True)
