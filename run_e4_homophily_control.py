#!/usr/bin/env python3
"""Attribute-similarity nominator control (requested by the DA / synthesis): the same
protocol as the GABM, but each agent picks the candidates that share the most
attribute values with it (ties broken at random), i.e. a trivial homophily rule
with no LLM. If this picker reproduces S1 as well as the LLM, the LLM's S1 pass is
trivial; if not, the LLM adds selectivity. Persona conditions: demographic
(gender, age group, office) and rich (all seven; age/seniority binned). LLM-free.
Output: <E4.RESULTS>/controls_homophily.json (harness chosen by SFP_HARNESS, same budgets as its GABM)"""
import os, sys, json, random, re, signal
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import metrics as M, gabm_lazega as GL

class Timeout(Exception): pass
def _alarm(sig, frm): raise Timeout()
signal.signal(signal.SIGALRM, _alarm)

def bins(a, richness):
    out = {"gender": a["gender"], "office": a["office"], "age": str(int(int(a["age"]) // 10))}
    if richness == "rich":
        out.update({"status": a["status"], "practice": a["practice"], "law_school": a["law_school"], "seniority": str(int(int(a["seniority"]) // 10))})
    return out

class HomophilyClient:
    def __init__(self, attrs, richness, seed=0):
        self.model = f"homophily-{richness}"; self.rng = random.Random(seed); self.calls = 0; self.cache_hits = 0; self.in_tokens = 0; self.out_tokens = 0
        self.feat = {i: bins(attrs[i], richness) for i in attrs}
    def complete_many(self, prompts, max_tokens=120, max_workers=16):
        outs = []
        for pr in prompts:
            self.calls += 1
            me = int(re.search(r"You are Lawyer (\d+)", pr).group(1)); b = int(re.search(r"exactly (\d+)", pr).group(1))
            ids = [int(x) for x in re.findall(r"^Lawyer (\d+)", pr.split("colleagues:\n", 1)[1], flags=re.M)]
            def sim(j): return sum(1 for k, v in self.feat[me].items() if self.feat[j].get(k) == v)
            self.rng.shuffle(ids); ids.sort(key=lambda j: -sim(j))
            outs.append(("[" + ", ".join(str(j) for j in ids[:b]) + "]", False))
        return outs
    def est_cost_usd(self): return 0.0

real_layers, nodes, attrs = E4.load_target(); T = E4.jload("target.json")
ref_covers = {ly: M.detect_communities(real_layers[ly], method="greedy", seed=E4.SEED) for ly in E4.LAYERS}
out = {"runs": []}
for richness in ("demographic", "rich"):
    for rec in (False, True):
        for seed in E4.SEEDS:
            signal.alarm(180)
            try:
                cl = HomophilyClient(attrs, richness, seed=seed)
                sim, meta = GL.run_gabm_lazega(cl, real_layers, nodes, attrs, seed=seed, persona_richness=richness, recommender=rec, **E4.harness_kwargs())
                prof = E4.profile(sim, real_layers, nodes, T, ref_covers)
                fr = prof["per_layer"]["friendship"]["phi"]
                out["runs"].append({"cell": f"{richness}/{'on' if rec else 'off'}", "richness": richness, "recommender": rec, "seed": seed, "S": prof["S"],
                                    "friendship_r_a": {a: fr[f"r_a:{a}"] for a in E4.ATTRS}, "edges": meta["edges"]})
                print(f"homophily {richness}/{'on' if rec else 'off'} s{seed}: " + " ".join(f"{c}={prof['S'][c]:.2f}" for c in E4.COMPONENTS), flush=True)
            except Timeout:
                print("TIMEOUT", richness, rec, seed, flush=True)
            finally:
                signal.alarm(0)
S = E4.jload("sandwich.json")
out["by_cell"] = {}
for cell in sorted({r["cell"] for r in out["runs"]}):
    rs = [r for r in out["runs"] if r["cell"] == cell]
    out["by_cell"][cell] = {c: {"mean": float(np.mean([r["S"][c] for r in rs])), **E4.verdicts([r["S"][c] for r in rs], S["floor"][c]["raw"], S["null_floor_raw"][c])} for c in E4.COMPONENTS}
    out["by_cell"][cell]["friendship_r_a"] = {a: float(np.mean([r["friendship_r_a"][a] for r in rs])) for a in E4.ATTRS}
E4.jdump(out, "controls_homophily.json")
for cell, d in out["by_cell"].items():
    print(cell, " ".join(f"{c}={d[c]['mean']:.2f}:{d[c]['verdict'][:4]}(c={d[c]['c']:.2f})" for c in E4.COMPONENTS), "| friendship r_a:", {a: round(v, 2) for a, v in d["friendship_r_a"].items()})
