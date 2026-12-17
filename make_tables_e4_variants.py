#!/usr/bin/env python3
"""LaTeX rows for the E3 control runs (results/gabm_lazega/variants.json, from
run_e4_variants.py): Table variants (verdicts of every control against the main
floor, null and rule) and the out-degree rows of Table degctl; plus the numbers
quoted in the text (Jaccard overlaps, per-attribute r_a, degree spread, S1 ranks)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "gabm_lazega_dryrun" if "--dry-run" in sys.argv else "gabm_lazega")
X = json.load(open(os.path.join(R, "variants.json")))
COMP = ["S1", "S2", "S3", "S4", "S5"]; LAYERS = ["advice", "friendship", "co-work"]


def mark(val, v, dec):
    t = f"{val:.{dec}f}"
    return {"FAIL": "\\textbf{" + t + "}", "PASS": "\\underline{" + t + "}"}.get(v, t)


def row(label, V):
    return f"{label} & " + " & ".join(f"{mark(V[c]['mean'], V[c]['verdict'], 3 if c == 'S3' else 2)} & {V[c]['c']:.2f}" for c in COMP) + " \\\\"


print("%% ---- Table variants ----")
print(row("Main harness, LLM (reference)", X["base"]["demographic/off"]["verdicts"]))
if "outdeg" in X:
    print(row("Out-degree budgets, LLM", X["outdeg"]["verdicts"]))
    for k, lab in (("random", "Out-degree budgets, random nominator"), ("similarity", "Out-degree budgets, similarity nominator")):
        if X["outdeg"]["anchors"].get(k):
            print(row(lab, X["outdeg"]["anchors"][k]["verdicts"]))
if "permattr" in X:
    print(row("Permuted attributes, displayed frame", X["permattr"]["displayed"]["verdicts"]))
    print(row("Permuted attributes, identifier frame", X["permattr"]["identifier"]["verdicts"]))
if "neutral" in X:
    print(row("Neutral office labels", X["neutral"]["verdicts"]))
if "extraseed" in X:
    print(row("\\texttt{demographic/on}, seeds 42--44", X["base"]["demographic/on"]["verdicts"]))
    print(row("\\texttt{demographic/on}, seeds 42--46", X["extraseed"]["verdicts_5"]))
print("u95:", X["u95"])

if "outdeg" in X:
    print("\n%% ---- Table degctl, out-degree rows (LLM, mean over 3 runs) ----")
    o = X["outdeg"]; t = X["target"]["degree"]
    for ly in LAYERS:
        dsim = o["S5_parts"][ly]; dc = o["degree_sequence_control"][ly]; d = o["degree"][ly]
        print(f"{ly:10s} & {t[ly]['k_min']} & {d['k_min']:.0f} & {t[ly]['k_max']} & {d['k_max']:.0f} & {dsim['S5_lambda2']:.1f} & {dc['D_lambda2_config']:.1f} & {dsim['S5_R']:.1f} & {dc['D_R_config']:.1f} \\\\")
    print("degree sd  target / equal (LLM) / outdeg LLM / outdeg random / outdeg similarity:")
    for ly in LAYERS:
        vals = [t[ly]["k_sd"], X["base"]["demographic/off"]["degree"][ly]["k_sd"], o["degree"][ly]["k_sd"]]
        vals += [o["anchors"][k]["degree"][ly]["k_sd"] for k in ("random", "similarity") if o["anchors"].get(k)]
        print(f"   {ly:10s} " + " / ".join(f"{v:.1f}" for v in vals))
    print("S5 parts (D_lambda2, D_R): equal LLM vs outdeg LLM vs outdeg random vs outdeg similarity")
    for ly in LAYERS:
        parts = [X["base"]["demographic/off"]["S5_parts"][ly], o["S5_parts"][ly]] + [o["anchors"][k]["S5_parts"][ly] for k in ("random", "similarity") if o["anchors"].get(k)]
        print(f"   {ly:10s} " + "  ".join(f"({p['S5_lambda2']:.1f}, {p['S5_R']:.1f})" for p in parts))
    print("budget summary per run:", [r["budget_summary"] for r in o["runs"]][:1])
    print("edges per run:", [{ly: r["per_layer"][ly]["edges"] for ly in LAYERS} for r in o["runs"]])

for key, lab in (("permattr", "permuted"), ("neutral", "neutral")):
    if key not in X:
        continue
    print(f"\n%% ---- {lab}: Jaccard with the real layers, r_a on friendship ----")
    frames = [("displayed", X[key]["displayed"]), ("identifier", X[key]["identifier"])] if key == "permattr" else [(key, X[key])]
    for ly in LAYERS:
        print(f"   {ly:10s} base {X['base']['demographic/off']['jaccard_real'][ly]:.3f}  " + "  ".join(f"{fr} {F['jaccard_real'][ly]:.3f}" for fr, F in frames))
    for a in ("gender", "office", "status", "practice"):
        print(f"   r_a friendship {a:9s} target {X['target']['r_a']['friendship'][a]:.2f}  base {X['base']['demographic/off']['r_a']['friendship'][a]:.2f}  "
              + "  ".join(f"{fr} {F['r_a']['friendship'][a]:.2f}" for fr, F in frames))
    for fr, F in frames:
        print(f"   {fr}: S1 c_r per seed {[round(x, 2) for x in F['verdicts']['S1']['c_per_seed']]}, d_null {F['verdicts']['S1']['d_null']:.2f}")

if "extraseed" in X:
    v5 = X["extraseed"]["verdicts_5"]["S1"]
    print(f"\n%% ---- extra seeds: S1 c_r {[round(x, 2) for x in v5['c_per_seed']]} c_bar={v5['c']:.3f} u95(5)={v5['u95']:.3f} verdict={v5['verdict']}; "
          f"new seeds only: {[round(x, 2) for x in X['extraseed']['verdicts_new_only']['S1']['c_per_seed']]}")
    for c in COMP:
        v = X["extraseed"]["verdicts_5"][c]
        print(f"   {c}: mean {v['mean']:.3f} c={v['c']:.2f} d={v['d_null']:.2f} verdict {v['verdict']} (3-seed: {X['base']['demographic/on']['verdicts'][c]['verdict']}, c={X['base']['demographic/on']['verdicts'][c]['c']:.2f})")
