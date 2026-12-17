#!/usr/bin/env python3
"""Edge-level overlap check for memorization (review request): Jaccard overlap between each simulated layer
and the real layer, for the LLM cells (saved graphs), the attribute-similarity nominator, the random
nominator and configuration-model draws (expected overlap by chance). Excess overlap of the LLM over an
attribute-only generator would be the signature of recalled edges. Also reports corr(D_beta, D_rdeg) over
the simulated layers. LLM-free. Output: <E4.RESULTS>/overlap.json (harness chosen by SFP_HARNESS)"""
import os, sys, json, csv, random, re
import numpy as np, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "src")); sys.path.insert(0, HERE)
import run_e4_lazega as E4
from sfp import gabm_lazega as GL, nulls as N

R = E4.RESULTS
real_layers, nodes, attrs = E4.load_target(); nodes = list(nodes)
def jacc(G, H):
    a = {frozenset(e) for e in G.edges()}; b = {frozenset(e) for e in H.edges()}
    return len(a & b) / len(a | b) if (a | b) else float("nan")
def bins(a, richness):
    out = {"gender": a["gender"], "office": a["office"], "age": str(int(int(a["age"]) // 10))}
    if richness == "rich":
        out.update({"status": a["status"], "practice": a["practice"], "law_school": a["law_school"], "seniority": str(int(int(a["seniority"]) // 10))})
    return out
class HomophilyClient:
    def __init__(self, richness, seed):
        self.rng = random.Random(seed); self.feat = {i: bins(attrs[i], richness) for i in attrs}
    def complete_many(self, prompts, max_tokens=120, max_workers=16):
        outs = []
        for pr in prompts:
            me = int(re.search(r"You are Lawyer (\d+)", pr).group(1)); b = int(re.search(r"exactly (\d+)", pr).group(1))
            ids = [int(x) for x in re.findall(r"^Lawyer (\d+)", pr.split("colleagues:\n", 1)[1], flags=re.M)]
            self.rng.shuffle(ids); ids.sort(key=lambda j: -sum(1 for k, v in self.feat[me].items() if self.feat[j].get(k) == v))
            outs.append(("[" + ", ".join(str(j) for j in ids[:b]) + "]", False))
        return outs
out = {}
for richness in ("demographic", "rich"):
    cell = f"{richness}/off"; res = {"llm": {}, "homophily": {}, "random": {}, "config": {}}
    for seed in E4.SEEDS:
        d = json.load(open(os.path.join(R, "graphs", f"{richness}_off_s{seed}_gpt-4o-mini.json")))
        for ly in E4.LAYERS:
            G = nx.Graph(); G.add_edges_from([tuple(e) for e in d[ly]]); res["llm"].setdefault(ly, []).append(jacc(G, real_layers[ly]))
        sim, _ = GL.run_gabm_lazega(HomophilyClient(richness, seed), real_layers, nodes, attrs, seed=seed, persona_richness=richness, recommender=False, **E4.harness_kwargs())
        for ly in E4.LAYERS: res["homophily"].setdefault(ly, []).append(jacc(sim[ly], real_layers[ly]))
        sim, _ = GL.run_gabm_lazega(GL.MockClient(seed=seed), real_layers, nodes, attrs, seed=seed, persona_richness=richness, recommender=False, **E4.harness_kwargs())
        for ly in E4.LAYERS: res["random"].setdefault(ly, []).append(jacc(sim[ly], real_layers[ly]))
        for ly in E4.LAYERS: res["config"].setdefault(ly, []).append(jacc(N.config_model_sample(real_layers[ly], 500 + seed), real_layers[ly]))
    out[cell] = {k: {ly: float(np.mean(v)) for ly, v in d_.items()} for k, d_ in res.items()}
    print(cell, {k: {ly: round(v, 3) for ly, v in d_.items()} for k, d_ in out[cell].items()}, flush=True)
rows = [r for r in csv.DictReader(open(os.path.join(R, "profiles_per_layer.csv"))) if r["model"] == "gpt-4o-mini"]
db = np.array([float(r["D_beta"]) for r in rows]); dr = np.array([float(r["D_r_deg"]) for r in rows])
out["corr_Dbeta_Drdeg_runs"] = {"pearson": float(np.corrcoef(db, dr)[0, 1]), "n": len(rows)}
print("corr(D_beta, D_rdeg) over %d simulated layers: %.2f" % (len(rows), out["corr_Dbeta_Drdeg_runs"]["pearson"]))
json.dump(out, open(os.path.join(R, "overlap.json"), "w"), indent=1)
