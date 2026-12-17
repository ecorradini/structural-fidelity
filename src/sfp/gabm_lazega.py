"""gabm_lazega.py -- LLM GABM aligned to the Lazega law-firm multiplex.

Design (decided 2026-09-22, see paper/revisione_stile_coerenza_paper.md):
  * agents ARE the 71 real nodes (same integer ids), so every alignment-
    dependent component (S3 against the reference cover) is well defined;
  * personas are built from the REAL node attributes (status, gender, office,
    seniority, age, practice, law school); persona_richness selects a subset:
        none        -> id only
        demographic -> gender, age, office
        rich        -> all seven attributes
    no community label and no network information is ever given to an agent;
  * three layers with their own prompt (advice, friendship, co-work);
  * DENSITY-MATCHED choice budget: each agent receives, per layer, a total
    number of choices T_i such that mean_i T_i = <k>_layer / 2, i.e. the
    expected number of simulated edges equals the real layer's edge count;
    per round an agent names b_layer alters (1 for friendship, 2 otherwise)
    until its budget is spent; already-connected alters are never offered
    again, so choices map 1:1 to new edges (up to simultaneous mutual picks);
  * recommender knob as before: candidate exposure biased toward the agents
    with the highest current degree (summed over layers).

Control variants (review round 1, 2026-09-23), all off by default so the
default prompts and random streams are exactly those of the main grid:
  * budget_mode="outdeg": T_i proportional to lawyer i's real per-layer
    out-degree in the directed survey data (colleagues named), scaled by
    m_layer / arcs_layer so the layer's edge count is still matched;
  * attr_perm={i: pi(i)}: agent i is shown (and shows) the attributes of
    lawyer pi(i), which breaks the identifier-to-attribute mapping;
  * labels="neutral": office and law-school names replaced by neutral labels.

Uses the cached, budget-capped LLMClient of gabm.py (same cache file: prompts
differ from the old grid, so no collision; the model name is part of the hash).
"""
import random
import re
import numpy as np
import networkx as nx

from .gabm import LLMClient, BudgetError, parse_ids  # noqa: F401

LAYERS = ("advice", "friendship", "co-work")
CHOICES_PER_ROUND = {"advice": 2, "friendship": 1, "co-work": 2}
CAND_K = 8

STATUS = {"1": "partner", "2": "associate"}
GENDER = {"1": "man", "2": "woman"}
OFFICE = {"1": "Boston office", "2": "Hartford office", "3": "Providence office"}
PRACTICE = {"1": "litigation", "2": "corporate law"}
LAW_SCHOOL = {"1": "Harvard or Yale law school", "2": "UConn law school", "3": "another law school"}
OFFICE_NEUTRAL = {"1": "Office A", "2": "Office B", "3": "Office C"}
LAW_SCHOOL_NEUTRAL = {"1": "School X", "2": "School Y", "3": "School Z"}
LABEL_MAPS = {"real": (OFFICE, LAW_SCHOOL), "neutral": (OFFICE_NEUTRAL, LAW_SCHOOL_NEUTRAL)}

PROMPTS = {
    "friendship": (
        "You are {self}.\n"
        "You are choosing colleagues at your law firm to socialize with outside work.\n"
        "Here are some colleagues:\n{cands}\n"
        "Reply with ONLY a JSON list of exactly {b} lawyer id number(s) you would "
        "socialize with. Example: [3, 7]"
    ),
    "advice": (
        "You are {self}.\n"
        "You are choosing colleagues at your law firm to go to for advice on professional matters.\n"
        "Here are some colleagues:\n{cands}\n"
        "Reply with ONLY a JSON list of exactly {b} lawyer id number(s) you would "
        "go to for advice. Example: [3, 7]"
    ),
    "co-work": (
        "You are {self}.\n"
        "You are choosing colleagues at your law firm to work with on cases.\n"
        "Here are some colleagues:\n{cands}\n"
        "Reply with ONLY a JSON list of exactly {b} lawyer id number(s) you would "
        "work with. Example: [3, 7]"
    ),
}


def persona_summary(i, a, richness, labels="real"):
    """Natural-language persona of lawyer i from real attributes a (strings)."""
    office, school = LABEL_MAPS[labels]
    if richness == "none":
        return f"Lawyer {i}"
    parts = []
    if richness in ("demographic", "rich"):
        parts += [GENDER.get(a["gender"], "person"), f"age {int(a['age'])}", office.get(a["office"], "")]
    if richness == "rich":
        parts = ([STATUS.get(a["status"], "")] + parts
                 + [PRACTICE.get(a["practice"], ""), f"{int(a['seniority'])} years with the firm",
                    school.get(a["law_school"], "")])
    return f"Lawyer {i}: " + ", ".join(p for p in parts if p)


def choice_budgets(target_layers, nodes, seed, mode="equal", out_degrees=None):
    """Per-agent total choices per layer so that sum_i T_i = m_layer exactly.

    mode="equal":  m_layer split evenly, the remainder to randomly chosen agents.
    mode="outdeg": T_i proportional to the real out-degree (out_degrees[layer][i]),
                   scaled by m_layer / arcs_layer; largest-remainder rounding with
                   random tie-breaking, so sum_i T_i = m_layer still holds.
    """
    rng = random.Random(seed)
    out = {}
    for ly, G in target_layers.items():
        m = G.number_of_edges(); n = len(nodes)
        if mode == "equal":
            base, extra = divmod(m, n)
            ids = list(nodes); rng.shuffle(ids)
            out[ly] = {i: base + (1 if k < extra else 0) for k, i in enumerate(ids)}
        elif mode == "outdeg":
            od = out_degrees[ly]; arcs = sum(od.get(i, 0) for i in nodes)
            quota = {i: od.get(i, 0) * m / arcs for i in nodes}
            T = {i: int(np.floor(quota[i])) for i in nodes}
            ids = list(nodes); rng.shuffle(ids)
            ids.sort(key=lambda i: T[i] - quota[i])          # largest remainder first; ties stay shuffled
            for i in ids[:m - sum(T.values())]:
                T[i] += 1
            out[ly] = T
        else:
            raise ValueError(f"unknown budget mode {mode!r}")
    return out


def derangement(nodes, seed):
    """Uniformly random permutation of the node ids with no fixed point, as {i: pi(i)}."""
    rng = random.Random(seed)
    ids = list(nodes)
    while True:
        img = ids[:]; rng.shuffle(img)
        if all(a != b for a, b in zip(ids, img)):
            return dict(zip(ids, img))


def _candidate_pool(node_ids, i, k, rng, recommender, degree_total, exclude):
    others = [j for j in node_ids if j != i and j not in exclude]
    if len(others) <= k:
        return others
    if not recommender:
        return rng.sample(others, k)
    w = np.array([degree_total.get(j, 0) + 1.0 for j in others], dtype=float)
    w /= w.sum()
    chosen = np.random.RandomState(rng.randint(0, 2**31 - 1)).choice(len(others), size=k, replace=False, p=w)
    return [others[c] for c in chosen]


def run_gabm_lazega(client, target_layers, nodes, attrs, seed=42,
                    persona_richness="demographic", recommender=False,
                    cand_k=CAND_K, layers=LAYERS, budget_mode="equal", out_degrees=None,
                    attr_perm=None, labels="real"):
    """Run the aligned, density-matched GABM. Returns (layer_graphs, meta).

    Prompts are dispatched round by round, layer by layer, all agents of a
    (round, layer) batch concurrently (same convention as gabm.run_gabm).
    The graphs carry the REAL attributes of each id; with attr_perm the agents
    saw those of pi(id) instead (relabel by attr_perm to score what they saw).
    """
    rng = random.Random(seed)
    node_ids = list(nodes)
    budgets = choice_budgets(target_layers, node_ids, seed, mode=budget_mode, out_degrees=out_degrees)
    shown = {i: attrs[attr_perm[i]] for i in node_ids} if attr_perm else attrs
    per_round = {ly: CHOICES_PER_ROUND[ly] for ly in layers}
    n_rounds = {ly: int(np.ceil(max(budgets[ly].values()) / per_round[ly])) for ly in layers}
    graphs = {ly: nx.Graph() for ly in layers}
    for ly in layers:
        graphs[ly].add_nodes_from(node_ids)
        for i in node_ids:
            for k, v in attrs[i].items():
                graphs[ly].nodes[i][k] = v
    meta = {"n": len(node_ids), "cand_k": cand_k, "seed": seed, "layers": list(layers),
            "persona_richness": persona_richness, "recommender": recommender,
            "model": getattr(client, "model", "?"), "rounds": n_rounds,
            "choices_per_round": per_round, "target_edges": {ly: target_layers[ly].number_of_edges() for ly in layers},
            "budget_mode": budget_mode, "labels": labels,
            "attr_perm": {str(i): int(j) for i, j in attr_perm.items()} if attr_perm else None,
            "budget_summary": {ly: {"min": min(budgets[ly].values()), "max": max(budgets[ly].values()),
                                    "sd": float(np.std(list(budgets[ly].values()))),
                                    "zeros": sum(1 for v in budgets[ly].values() if v == 0)} for ly in layers},
            "prompts": 0, "completed": True, "abort_reason": None}
    remaining = {ly: dict(budgets[ly]) for ly in layers}
    degree_total = {i: 0 for i in node_ids}
    rounds_used = {ly: 0 for ly in layers}
    max_rounds = 2 * max(n_rounds.values())   # budgets are spent only by VALID picks; extra rounds top up
    try:
        for r in range(max_rounds):
            if all(v <= 0 for ly in layers for v in remaining[ly].values()):
                break
            for ly in layers:
                order = [i for i in node_ids if remaining[ly][i] > 0]
                if not order:
                    continue
                rounds_used[ly] += 1
                rng.shuffle(order)
                prompts, cands, bs = [], [], []
                for i in order:
                    b = min(per_round[ly], remaining[ly][i])
                    excl = set(graphs[ly].neighbors(i))
                    cand = _candidate_pool(node_ids, i, cand_k, rng, recommender, degree_total, excl)
                    if not cand:
                        continue
                    block = "\n".join(persona_summary(c, shown[c], persona_richness, labels) for c in cand)
                    prompts.append(PROMPTS[ly].format(self=persona_summary(i, shown[i], persona_richness, labels),
                                                      cands=block, b=b))
                    cands.append((i, cand)); bs.append(b)
                if not prompts:
                    continue
                meta["prompts"] += len(prompts)
                outs = client.complete_many(prompts)
                hit_budget = False
                for (i, cand), b, out in zip(cands, bs, outs):
                    text = out[0]
                    if text is None:
                        hit_budget = True
                        continue
                    picks = parse_ids(text, set(cand))[:b]
                    for j in picks:
                        if not graphs[ly].has_edge(i, j):
                            graphs[ly].add_edge(i, j)
                            degree_total[i] += 1; degree_total[j] += 1
                    remaining[ly][i] -= len(picks)   # only valid picks consume budget (unusable replies get re-asked)
                if hit_budget:
                    raise BudgetError("MAX_CALLS reached mid-batch")
    except BudgetError as e:
        meta["completed"] = False; meta["abort_reason"] = str(e)
    meta["edges"] = {ly: graphs[ly].number_of_edges() for ly in layers}
    meta["rounds_used"] = rounds_used
    meta["unspent_budget"] = {ly: int(sum(max(v, 0) for v in remaining[ly].values())) for ly in layers}
    return graphs, meta


class MockClient:
    """Offline stand-in for LLMClient: picks random valid ids from the prompt.
    Used for dry runs (exact prompt/token accounting, end-to-end pipeline test)."""
    def __init__(self, model="mock", seed=0):
        self.model = model; self.rng = random.Random(seed)
        self.calls = 0; self.cache_hits = 0; self.in_tokens = 0; self.out_tokens = 0
        try:
            import tiktoken
            self._enc = tiktoken.get_encoding("o200k_base")
        except Exception:
            self._enc = None
    def complete_many(self, prompts, max_tokens=120, max_workers=16):
        outs = []
        for pr in prompts:
            self.calls += 1
            self.in_tokens += len(self._enc.encode(pr)) if self._enc else len(pr) // 4
            b = int(re.search(r"exactly (\d+)", pr).group(1))
            ids = re.findall(r"^Lawyer (\d+)", pr.split("colleagues:\n", 1)[1], flags=re.M)
            picks = self.rng.sample(ids, min(b, len(ids)))
            text = "[" + ", ".join(picks) + "]"
            self.out_tokens += len(self._enc.encode(text)) if self._enc else 4
            outs.append((text, False))
        return outs
    def est_cost_usd(self):
        return 0.0


def _similarity_features(a, richness):
    out = {"gender": a["gender"], "office": a["office"], "age": str(int(int(a["age"]) // 10))}
    if richness == "rich":
        out.update({"status": a["status"], "practice": a["practice"], "law_school": a["law_school"],
                    "seniority": str(int(int(a["seniority"]) // 10))})
    return out


class SimilarityClient:
    """Offline attribute-similarity nominator: picks the candidates sharing the most
    attribute values with the agent (age and seniority binned by decade), ties at
    random. Same rule as the HomophilyClient of run_e4_homophily_control.py."""
    def __init__(self, attrs, richness, seed=0):
        self.model = f"homophily-{richness}"; self.rng = random.Random(seed)
        self.calls = 0; self.cache_hits = 0; self.in_tokens = 0; self.out_tokens = 0
        self.feat = {i: _similarity_features(attrs[i], richness) for i in attrs}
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
    def est_cost_usd(self):
        return 0.0
