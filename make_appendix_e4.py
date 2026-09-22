#!/usr/bin/env python3
"""Writes ../paper/appendix_e4detail.tex: per-seed floor ranks, per-layer verdicts for every cell of the
simulation grid, and per-attribute assortativity divergences (reference model). Reads verdicts.json and
profiles_per_layer.csv only."""
import os, csv, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results", "gabm_lazega")
V = json.load(open(os.path.join(R, "verdicts.json"))); COMP = ["S1", "S2", "S3", "S4", "S5"]
order = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]
def mark(val, v, dec):
    t = f"{val:.{dec}f}"
    return {"FAIL": "\\textbf{" + t + "}", "PASS": "\\underline{" + t + "}"}.get(v, t)
L = []
L.append("""\\section{Per-seed, per-layer and per-attribute detail of the simulation study}
\\label{app:e4detail}
Tables~\\ref{tab:perseed}--\\ref{tab:perattr} give the detail behind the
layer-averaged verdicts of Section~\\ref{sec:exp-gabm}: the per-seed floor ranks
$c_r$ that the rule of \\eqref{eq:verdict} averages, the per-layer verdicts of
every cell, and the per-attribute assortativity divergences that $S_1$ averages.
All values are for the reference model (\\texttt{gpt-4o-mini}). Sources:
\\texttt{gabm\\_lazega/verdicts.json}, \\texttt{profiles\\_per\\_layer.csv}.

\\begin{table}[htbp]
\\centering
\\caption{Per-seed floor ranks $c_r$ (seeds $42$, $43$, $44$) behind each
layer-averaged verdict of the main grid; the rule declares FAIL when their mean
$\\bar c\\ge u_{0.95}(3)=0.777$ and PASS when $\\bar c<u_{0.95}(3)$, every $c_r<0.95$
and the cell beats the null.}
\\label{tab:perseed}
\\scriptsize\\setlength{\\tabcolsep}{3pt}
\\begin{tabular}{ll ccccc}
\\toprule
Persona & Rec. & $S_1$ & $S_2$ & $S_3$ & $S_4$ & $S_5$ \\\\
\\midrule""")
for cell in order:
    d = V["cells"][cell]; rich, rec = cell.split("/")
    L.append(f"{rich} & {rec} & " + " & ".join("/".join(f"{x:.2f}".replace("0.", ".", 1) if x < 1 else f"{x:.2f}" for x in d[c]["c_per_seed"]) for c in COMP) + " \\\\")
L.append("""\\bottomrule
\\end{tabular}
\\end{table}

\\begin{table}[htbp]
\\centering
\\caption{Per-layer components (mean over three seeds) with the per-layer
floor rank $\\bar c$ in parentheses and the verdict of the rule against the
per-layer floor (\\textbf{bold} FAIL, \\underline{underlined} PASS, plain
inconclusive) for every cell of the main grid; $S_2$ is a multiplex quantity
and has no per-layer value.}
\\label{tab:perlayer-all}
\\scriptsize\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{lll cccc}
\\toprule
Persona & Rec. & Layer & $S_1$ & $S_3$ & $S_4$ & $S_5$ \\\\
\\midrule""")
for cell in order:
    d = V["cells"][cell]; rich, rec = cell.split("/")
    if "per_layer" not in d: continue
    for k, ly in enumerate(("advice", "friendship", "co-work")):
        pl = d["per_layer"][ly]
        L.append(f"{rich if k == 0 else ''} & {rec if k == 0 else ''} & {ly} & " + " & ".join(f"{mark(pl[c]['mean'], pl[c]['verdict'], 3 if c == 'S3' else 2)} ({pl[c]['c']:.2f})" for c in ("S1", "S3", "S4", "S5")) + " \\\\")
    L.append("\\addlinespace[2pt]")
L.append("""\\bottomrule
\\end{tabular}
\\end{table}
""")
rows = [r for r in csv.DictReader(open(os.path.join(R, "profiles_per_layer.csv"))) if r["model"] == "gpt-4o-mini"]
attrs = ["status", "gender", "office", "practice", "law_school"]
L.append("""\\begin{table}[htbp]
\\centering
\\caption{Per-attribute assortativity divergences $D_{r_a}$ (null-SD units;
mean over three seeds and three layers) for every cell of the main grid, with
the degree-assortativity divergence $D_{r_{\\deg}}$; $S_1$ is
$\\tfrac12(D_{r_{\\deg}}+\\overline{D}_{r_a})$. The attributes an agent sees are
gender, age and office (demographic) or all seven (rich).}
\\label{tab:perattr}
\\scriptsize\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{ll cccccc}
\\toprule
Persona & Rec. & $D_{r_{\\deg}}$ & status & gender & office & practice & law school \\\\
\\midrule""")
for cell in order:
    rs = [r for r in rows if r["cell"] == cell]; rich, rec = cell.split("/")
    if not rs: continue
    vals = [np.mean([float(r["D_r_deg"]) for r in rs])] + [np.mean([float(r[f"D_r_a:{a}"]) for r in rs]) for a in attrs]
    L.append(f"{rich} & {rec} & " + " & ".join(f"{v:.1f}" for v in vals) + " \\\\")
L.append("""\\bottomrule
\\end{tabular}
\\end{table}
""")
out = os.path.join(HERE, "..", "paper", "appendix_e4detail.tex"); open(out, "w").write("\n".join(L)); print("wrote", out, len(L), "lines")
