#!/usr/bin/env python3
"""Writes ../paper/appendix_e4detail.tex: for the E3 harness reported in the paper (out-degree
budgets, results/gabm_lazega_outdeg) the per-seed floor ranks, the per-layer verdicts of every
cell and the per-attribute assortativity divergences; for the first harness (equal budgets,
results/gabm_lazega) the per-cell profile of its grid and the memorization controls run on it.
Reads verdicts.json, profiles_per_layer.csv and variants.json only."""
import os, csv, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results", "gabm_lazega_outdeg")          # E3 harness of the paper
R1 = os.path.join(HERE, "results", "gabm_lazega")                # first harness (equal budgets)
XB = json.load(open(os.path.join(R, "variants.json"))).get("borderline", {}) if os.path.exists(os.path.join(R, "variants.json")) else {}
V = json.load(open(os.path.join(R, "verdicts.json"))); V1 = json.load(open(os.path.join(R1, "verdicts.json")))
XP = os.path.join(R1, "variants.json"); X = json.load(open(XP)) if os.path.exists(XP) else {}
COMP = ["S1", "S2", "S3", "S4", "S5"]
order = ["none/off", "none/on", "demographic/off", "demographic/on", "rich/off", "rich/on"]


def fc(x):
    return f"{x:.2f}".replace("0.", ".", 1) if x < 1 else f"{x:.2f}"


def mark(val, v, dec):
    t = f"{val:.{dec}f}"
    return {"FAIL": "\\textbf{" + t + "}", "PASS": "\\underline{" + t + "}"}.get(v, t)


def cellrow(label, d):
    return f"{label} & " + " & ".join(f"{mark(d[c]['mean'], d[c]['verdict'], 3 if c == 'S3' else 2)} & {fc(d[c]['c'])}" for c in COMP) + " \\\\"


L = []
L.append("""\\section{Per-seed, per-layer and per-attribute detail of the simulation study}
\\label{app:e4detail}
Tables~\\ref{tab:perseed}--\\ref{tab:perattr} give the detail behind the
layer-averaged verdicts of Section~\\ref{sec:exp-gabm}: the per-seed floor ranks
$c_r$ that the rule of \\eqref{eq:verdict} averages, the per-layer verdicts of
every cell, and the per-attribute assortativity divergences that $S_1$ averages.
All values are for the reference model (\\texttt{gpt-4o-mini}) under out-degree
budgets. Tables~\\ref{tab:gabm-first} and~\\ref{tab:memo} report the first
harness (equal budgets) and the memorization controls run on it. Sources:
\\texttt{gabm\\_lazega\\_outdeg/verdicts.json}, \\texttt{profiles\\_per\\_layer.csv};
\\texttt{gabm\\_lazega/verdicts.json}, \\texttt{variants.json}.

\\begin{table}[htbp]
\\centering
\\caption{Per-seed floor ranks $c_r$ (seeds $42$, $43$, $44$) behind each
layer-averaged verdict of the main grid; the rule declares FAIL when their mean
$\\bar c\\ge u_{0.95}(3)=0.777$ and PASS when $\\bar c<u_{0.95}(3)$, every $c_r<0.95$
and the cell beats the null.""" + (""" The last rows give two further seeds ($45$, $46$) of
the cells with a verdict within $0.05$ of the threshold; over their five seeds
the rule uses $u_{0.95}(5)=0.713$.""" if XB else "") + """}
\\label{tab:perseed}
\\scriptsize\\setlength{\\tabcolsep}{3pt}
\\begin{tabular}{ll ccccc}
\\toprule
Persona & Rec. & $S_1$ & $S_2$ & $S_3$ & $S_4$ & $S_5$ \\\\
\\midrule""")
for cell in order:
    d = V["cells"][cell]; rich, rec = cell.split("/")
    L.append(f"{rich} & {rec} & " + " & ".join("/".join(fc(x) for x in d[c]["c_per_seed"]) for c in COMP) + " \\\\")
if XB:
    L.append("\\midrule")
    for cell in order:
        if cell in XB:
            rich, rec = cell.split("/"); d = XB[cell]["verdicts_new_only"]
            L.append(f"{rich} & {rec}, seeds 45, 46 & " + " & ".join("/".join(fc(x) for x in d[c]["c_per_seed"]) for c in COMP) + " \\\\")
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
    if "per_layer" not in d:
        continue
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
    if not rs:
        continue
    vals = [np.mean([float(r["D_r_deg"]) for r in rs])] + [np.mean([float(r[f"D_r_a:{a}"]) for r in rs]) for a in attrs]
    L.append(f"{rich} & {rec} & " + " & ".join(f"{v:.1f}" for v in vals) + " \\\\")
L.append("""\\bottomrule
\\end{tabular}
\\end{table}
""")

# ---- first harness: grid profile -----------------------------------------------------
extra = ""
if "extraseed" in X:
    v5 = X["extraseed"]["verdicts_5"]["S1"]
    extra = (f" With two more seeds ($45$, $46$) the one borderline verdict, \\texttt{{demographic/on}} $S_1$,"
             f" stays a FAIL: $\\bar c={v5['c']:.2f}$ over five seeds against $u_{{0.95}}(5)={v5['u95']:.3f}$.")
L.append("""\\begin{table}[htbp]
\\centering
\\caption{First harness (equal nomination budgets): per-cell profile of the
main grid (mean over three seeds) with the mean floor rank $\\bar c$ and the
verdict of \\eqref{eq:verdict} (\\textbf{bold} FAIL, \\underline{underlined}
PASS, plain inconclusive), against the same floor and null as the main
grid.""" + extra + """ Source: \\texttt{gabm\\_lazega/verdicts.json}.}
\\label{tab:gabm-first}
\\scriptsize\\setlength{\\tabcolsep}{2.6pt}
\\begin{tabular}{ll cc cc cc cc cc}
\\toprule
Persona & Rec. & $S_1$ & $\\bar c$ & $S_2$ & $\\bar c$ & $S_3$ & $\\bar c$ & $S_4$ & $\\bar c$ & $S_5$ & $\\bar c$ \\\\
\\midrule""")
for cell in order:
    rich, rec = cell.split("/")
    L.append(cellrow(f"{rich} & {rec}", V1["cells"][cell]))
L.append("""\\bottomrule
\\end{tabular}
\\end{table}
""")

# ---- memorization controls (first harness) -------------------------------------------
if "permattr" in X and "neutral" in X:
    base = X["base"]["demographic/off"]
    mem = [("reference cell", base),
           ("permuted, attributes shown", X["permattr"]["displayed"]),
           ("permuted, identifiers", X["permattr"]["identifier"]),
           ("neutral office labels", X["neutral"])]
    L.append("""\\begin{table}[htbp]
\\centering
\\caption{Memorization controls (first harness, \\texttt{demographic/off}, three
seeds). With permuted attributes every agent was shown another lawyer's
attribute vector; the same runs are scored with each node carrying the
attributes its agent was shown, and with the attributes of its identifier,
which the agent never saw. Components with the verdict of the rule
(\\textbf{bold} FAIL, \\underline{underlined} PASS, plain inconclusive); $J$
is the Jaccard overlap of the simulated advice/friendship/co-work layers with
the real ones, and $r_{\\mathrm{office}}$ the office assortativity of the
friendship layer (target $%.2f$). Source: \\texttt{gabm\\_lazega/variants.json}.}
\\label{tab:memo}
\\footnotesize\\setlength{\\tabcolsep}{3.5pt}
\\begin{tabular}{l ccccc cc}
\\toprule
Run & $S_1$ & $S_2$ & $S_3$ & $S_4$ & $S_5$ & $J$ & $r_{\\mathrm{office}}$ \\\\
\\midrule""" % X["target"]["r_a"]["friendship"]["office"])
    for lab, F in mem:
        d = F["verdicts"]
        J = "/".join(f"{F['jaccard_real'][ly]:.2f}".replace("0.", ".", 1) for ly in ("advice", "friendship", "co-work"))
        L.append(f"{lab} & " + " & ".join(mark(d[c]['mean'], d[c]['verdict'], 3 if c == 'S3' else 2) for c in COMP)
                 + f" & {J} & ${F['r_a']['friendship']['office']:.2f}$ \\\\")
    L.append("""\\bottomrule
\\end{tabular}
\\end{table}
""")
out = os.path.join(HERE, "..", "paper", "appendix_e4detail.tex"); open(out, "w").write("\n".join(L)); print("wrote", out, len(L), "lines")
