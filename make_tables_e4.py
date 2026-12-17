#!/usr/bin/env python3
"""make_tables_e4.py -- LaTeX table rows + key numbers for the E4 section from
results/<dir>/verdicts.json and graphs/*.profile.json. Usage: python3 make_tables_e4.py [gabm_lazega]"""
import os, sys, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else ("gabm_lazega" if os.environ.get("SFP_HARNESS", "equal") == "equal" else "gabm_lazega_" + os.environ["SFP_HARNESS"])
R = os.path.join(HERE, "results", D); V = json.load(open(os.path.join(R, "verdicts.json")))
runs = [json.load(open(os.path.join(R, "graphs", f))) for f in sorted(os.listdir(os.path.join(R, "graphs"))) if f.endswith(".profile.json")]
COMP = ["S1", "S2", "S3", "S4", "S5"]; LAY = ["advice", "friendship", "co-work"]
order = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]
def fmt(v, d=2): return "--" if v is None or v != v else f"{v:.{d}f}"
def cell_row(cell):
    parts = []
    for c in COMP:
        e = V["cells"][cell][c]; m = fmt(e["mean"], 3 if c == "S3" else 2); cc = f"{e['c']:.2f}"
        cc = "\\textbf{" + cc + "}" if e["verdict"] == "FAIL" else ("\\underline{" + cc + "}" if e["verdict"] == "PASS" else cc)
        parts += [m, cc]
    return " & ".join(parts)
print("%% ---- Table: per-cell profile (mean over seeds) with FAIL-confidence c (bold = FAIL, underline = PASS) ----")
for cell in order:
    if cell in V["cells"]:
        rich, rec = cell.split("/"); print(f"{rich:12s} & {rec:3s} & {cell_row(cell)} \\\\")
print("\n%% ---- floor / anchors ----")
print("floor median:", {c: round(V["floor"][c]["median"], 3) for c in COMP}); print("floor q05/q95:", {c: (round(V["floor"][c]["q05"], 3), round(V["floor"][c]["q95"], 3)) for c in COMP})
print("null floor:", {c: round(V["null_floor"][c], 3) for c in COMP}); print("classical:", {c: round(V["classical"][c], 3) for c in COMP})
print("\n%% ---- per-layer breakdown, main model, mean over seeds per cell ----")
main = [r for r in runs if r["model"] == "gpt-4o-mini"]
for cell in order:
    rs = [r for r in main if r["cell"] == cell]
    if not rs: continue
    for ly in LAY:
        P = [r["profile"]["per_layer"][ly] for r in rs]
        D_ = {k: np.mean([p["D"][k] for p in P]) for k in ("r_deg", "beta", "lambda2", "R_targ")}
        ra = np.mean([p["S1_ra_mean"] for p in P]); s3 = np.mean([p["S3"] for p in P]); nmi = np.mean([p["S3_nmi"] for p in P]); om = np.mean([p["S3_omega"] for p in P])
        edges = np.mean([p["edges"] for p in P]); rdeg = np.mean([p["phi"]["r_deg"] for p in P]); beta = np.mean([p["phi"]["beta"] for p in P])
        print(f"{cell:16s} {ly:10s} & D_rdeg={D_['r_deg']:.2f} & mean D_ra={ra:.2f} & D_beta={D_['beta']:.2f} & D_lam2={D_['lambda2']:.2f} & D_R={D_['R_targ']:.2f} & S3={s3:.3f} (NMI {nmi:.2f}, Omega {om:.2f}) & edges={edges:.0f} & r_deg={rdeg:+.3f} beta={beta:.3f}")
print("\n%% ---- attribute assortativity per attribute (friendship layer, rich/off vs target) ----")
T = json.load(open(os.path.join(R, "target.json")))
for cell in ("none/off", "demographic/off", "rich/off"):
    rs = [r for r in main if r["cell"] == cell]
    if rs:
        print(cell, {a: (round(T["layers"]["friendship"]["phi"][f"r_a:{a}"], 2), round(np.mean([r["profile"]["per_layer"]["friendship"]["phi"][f"r_a:{a}"] for r in rs]), 2)) for a in ("status", "gender", "office", "practice", "law_school")})
print("\n%% ---- model size ----")
for m, d in V.get("model_size", {}).items():
    print(m, " & ".join(f"{fmt(d[c]['mean'], 3 if c == 'S3' else 2)} ({d[c]['c']:.2f} {d[c]['verdict'][:4]})" for c in COMP), "| n_seeds", len(d["S1"]["values"]))
print("\n%% ---- ablations ----")
for k, v in V.get("ablations", {}).items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
print("\n%% ---- concordance (Kendall tau of baseline vs SFP component over cell means) ----")
for c, d in V.get("concordance", {}).items():
    print(c, {k: (round(v["tau"], 2), round(v["p"], 3)) for k, v in d.items() if k in ("degree_mmd", "idgg", "clustering_mmd", "netlsd", "portrait", "dmeasure", "control_mmd")})
print("\n%% ---- baselines per cell (mean over seeds, mean over layers) ----")
for cell in order:
    rs = [r for r in main if r["cell"] == cell]
    if rs: print(cell, {k: round(np.mean([r["baselines"]["agg"][k] for r in rs]), 3) for k in ("degree_mmd", "idgg", "clustering_mmd", "netlsd", "portrait", "dmeasure")})
print("\n%% ---- calls / tokens ----")
try:
    led = [json.loads(l) for l in open(os.path.join(R, "token_log.jsonl"))]
    by_model = {}
    for l in led: by_model[l["model"]] = l
    for m, l in by_model.items(): print(m, "calls", l["calls"], "in", l["in_tokens"], "out", l["out_tokens"], "list-price $", round(l["est_cost_usd_listprice"], 2))
except FileNotFoundError: pass
