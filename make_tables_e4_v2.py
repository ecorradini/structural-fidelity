#!/usr/bin/env python3
"""LaTeX rows for the revised E4 tables (two-sided sandwich rule): per-cell values with c (floor), d (null) and verdict;
anchors incl. random nominator; per-layer verdicts for the reference cell; calibrated baselines; E2 baselines in null-SD."""
import os, sys, json, csv, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
R = E4.RESULTS   # harness chosen by SFP_HARNESS
V = json.load(open(os.path.join(R, "verdicts.json"))); C = json.load(open(os.path.join(R, "controls.json"))); BC = json.load(open(os.path.join(R, "baselines_calibrated.json")))
S = json.load(open(os.path.join(R, "sandwich.json")))
COMP = ["S1", "S2", "S3", "S4", "S5"]; order = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]
def mark(val, v, dec):
    t = f"{val:.{dec}f}"
    return {"FAIL": "\\textbf{" + t + "}", "PASS": "\\underline{" + t + "}"}.get(v, t)
print("%% ---- Table gabm-profile: value (bold FAIL, underline PASS, plain inconclusive) and c ----")
for cell in order:
    d = V["cells"][cell]; rich, rec = cell.split("/")
    print(f"{rich:12s} & {rec:3s} & " + " & ".join(f"{mark(d[c]['mean'], d[c]['verdict'], 3 if c == 'S3' else 2)} & {d[c]['c']:.2f}" for c in COMP) + " \\\\")
print("%% ---- anchors (mean value; c of the anchor draws vs floor; verdict of the anchor by the rule) ----")
for key, lab in (("null_floor", "Null floor (configuration model)"), ("classical", "Classical (per-layer DCSBM)")):
    av = V["anchor_verdicts"][key]
    print(f"{lab} & " + " & ".join(f"{mark(S[key][c], av[c]['verdict'], 3 if c == 'S3' else 2)} & {av[c]['c_all_draws']:.2f}" for c in COMP) + " \\\\")
rn = C["random_nominator"]["mean"]
print("Random nominator (same protocol) & " + " & ".join(f"{rn[c]:.{3 if c == 'S3' else 2}f} & --" for c in COMP) + " \\\\")
H = json.load(open(os.path.join(R, "controls_homophily.json")))
for cell, lab in (("demographic/off", "Attribute-similarity nominator, demographic"), ("rich/off", "Attribute-similarity nominator, rich")):
    d = H["by_cell"][cell]
    print(f"{lab} & " + " & ".join(f"{mark(d[c]['mean'], d[c]['verdict'], 3 if c == 'S3' else 2)} & {d[c]['c']:.2f}" for c in COMP) + " \\\\")
print("floor median & " + " & ".join(f"{S['floor'][c]['median']:.{3 if c == 'S3' else 2}f} & " for c in COMP) + " \\\\")
print("\n%% ---- model table ----")
for m in ("gpt-4.1-nano", "gpt-4o-mini", "gpt-4.1"):
    if m not in V["model_size"]:
        print(f"%% {m}: no runs yet"); continue
    d = V["model_size"][m]; print(f"\\texttt{{{m}}} & " + " & ".join(f"{mark(d[c]['mean'], d[c]['verdict'], 3 if c == 'S3' else 2)} & {d[c]['c']:.2f}" for c in COMP) + " \\\\")
print("\n%% ---- per-layer verdicts, demographic/off ----")
pl = V["cells"]["demographic/off"]["per_layer"]
for ly in ("advice", "friendship", "co-work"):
    print(f"{ly:10s} & " + " & ".join(f"{mark(pl[ly][c]['mean'], pl[ly][c]['verdict'], 3 if c == 'S3' else 2)} ({pl[ly][c]['c']:.2f})" for c in ("S1", "S3", "S4", "S5")) + " \\\\")
print("\n%% ---- degree-sequence control (gpt-4o-mini runs, mean over 18) ----")
dc = C["degree_sequence_control"]
for ly in ("advice", "friendship", "co-work"):
    sims = [v["layers"][ly] for k, v in dc.items() if not k.startswith("target_") and v["model"] == "gpt-4o-mini"]
    t = dc["target_" + ly]
    print(f"{ly:10s} & {t['k_min']} & {np.mean([x['k_min'] for x in sims]):.0f} & {t['k_max']} & {np.mean([x['k_max'] for x in sims]):.0f} & {np.mean([x['D_lambda2_sim'] for x in sims]):.1f} & {np.mean([x['D_lambda2_config_same_degrees'] for x in sims]):.1f} & {np.mean([x['D_R_sim'] for x in sims]):.1f} & {np.mean([x['D_R_config_same_degrees'] for x in sims]):.1f} \\\\"
          f"   %% k_sd target {t['k_sd']:.1f} sim {np.mean([x['k_sd'] for x in sims]):.1f}; n_runs {len(sims)}")
print("\n%% ---- calibrated baselines (gpt-4o-mini cells): verdict (c,d) ----")
BL = ["degree_mmd", "idgg", "clustering_mmd", "netlsd", "portrait", "dmeasure"]
for cell in order:
    d = BC["verdicts"][f"{cell}|gpt-4o-mini"]; rich, rec = cell.split("/")
    print(f"{rich:12s} & {rec:3s} & " + " & ".join(f"{d[k]['verdict'][0]} ({d[k]['c']:.2f}, {d[k]['d_null']:.2f})" for k in BL) + " \\\\")
print("\n%% ---- E2 baselines in null-SD units (max |z| over sweep) ----")
sw = json.load(open(os.path.join(HERE, "results", "sensitivity_full", "baselines_nullsd.json")))
for name in ("aarhus_lunch", "asnr_macaque_grooming"):
    print(name, {k: round(max(abs(s_[f"{k}_nullsd"]) for s_ in sw[name]["steps"]), 1) for k in BL}, "| range:", {k: round(max(s_[f"{k}_nullsd"] for s_ in sw[name]["steps"]) - min(s_[f"{k}_nullsd"] for s_ in sw[name]["steps"]), 1) for k in BL})
print("\n%% ---- ANOVA ----")
for c in COMP: print(c, {k: (round(v["F"], 1), round(v["p"], 3)) for k, v in V["anova"][c].items()})
print("concordance:", V["concordance_summary"]["n_tests"], "tests;", [(x["component"], x["baseline"], round(x["tau"], 2), round(x["p"], 3)) for x in V["concordance_summary"]["significant_at_0.05"]], "| Bonferroni alpha", round(V["concordance_summary"]["bonferroni_alpha"], 4))
print("\n%% ---- floor inflation ----", {ly: {k: round(v, 2) for k, v in d.items()} for ly, d in C["floor_inflation"].items()})
print("thresholds: u95(3)=%.3f u05(3)=%.3f" % (V["cells"]["none/off"]["S1"]["u95"], V["cells"]["none/off"]["S1"]["u05"]))
print("demographic/off baselines:", {k: (BC["verdicts"]["demographic/off|gpt-4o-mini"][k]["verdict"], round(BC["verdicts"]["demographic/off|gpt-4o-mini"][k]["c"], 2), round(BC["verdicts"]["demographic/off|gpt-4o-mini"][k]["d_null"], 2)) for k in BL})
