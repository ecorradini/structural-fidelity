"""gabm.py -- LLM GABM runner producing a 2-layer multiplex + node attributes.

Knobs (README Section 6/10):
  - persona_richness in {none, demographic, rich}
  - recommender (bool): when True, candidate alters are biased toward current
    high-degree nodes (algorithmic-exposure homogenization, README H4/Section 10)
  - model (str): OpenAI model id; verified before a large run, falls back if 404
  - n, rounds, seed

Produces layers {"friendship", "professional"} over a shared agent set with node
attributes (leaning, interest_topic, and -- for rich personas -- age_group,
openness). The key is read from <repo>/.env (OPENAI_KEY=...), passed explicitly,
never printed. LLM calls are cached (sha256 of prompt) and a hard call budget is
enforced.
"""
import os
import json
import time
import hashlib
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_ENV = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".env"))
CACHE_PATH = os.path.normpath(os.path.join(HERE, "..", "..", "results", "llm_cache.jsonl"))

DEFAULT_MODEL = "gpt-4o-mini"
TEMPERATURE = 0.7
# USD per 1k tokens; used only for cost estimation, not billing
MODEL_PRICE = {
    "gpt-4o-mini": {"in_per_1k": 0.00015, "out_per_1k": 0.0006},
    "gpt-4o": {"in_per_1k": 0.0025, "out_per_1k": 0.01},
}

TOPICS = ["sports", "politics", "tech", "art", "science"]
LEANINGS = ["A", "B"]
AGE_GROUPS = ["18-29", "30-44", "45-64", "65+"]
OPENNESS = ["low", "medium", "high"]


# ---------------------------------------------------------------------------
# Key + cache + client
# ---------------------------------------------------------------------------

def read_key(env_path=ROOT_ENV):
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("OPENAI_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("OPENAI_KEY not found in .env")


def _prompt_hash(prompt, model):
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()


class BudgetError(Exception):
    pass


class LLMClient:
    def __init__(self, model=DEFAULT_MODEL, max_calls=1000, cache_path=CACHE_PATH,
                 env_path=ROOT_ENV):
        from openai import OpenAI
        self.client = OpenAI(api_key=read_key(env_path))
        self.model = model
        self.max_calls = max_calls
        self.cache_path = cache_path
        self.calls = 0
        self.cache_hits = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.cache = {}
        self.aborted = False
        self._lock = threading.Lock()   # guards counters, cache dict, file append
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self.cache[rec["hash"]] = rec["response"]
                    except Exception:
                        pass

    def _append_cache(self, h, prompt, response):
        with open(self.cache_path, "a") as f:
            f.write(json.dumps({"hash": h, "prompt": prompt,
                                "model": self.model, "response": response}) + "\n")

    def verify_model(self):
        """2-call-free check the model id resolves; returns True/False."""
        try:
            self.client.models.retrieve(self.model)
            return True
        except Exception:
            return False

    def complete(self, prompt, max_tokens=120):
        """Return (text, from_cache). Thread-safe. Respects budget; raises
        BudgetError over cap. The (slow) API call happens OUTSIDE the lock so a
        pool of threads can be in flight simultaneously."""
        h = _prompt_hash(prompt, self.model)
        with self._lock:
            if h in self.cache:
                self.cache_hits += 1
                return self.cache[h], True
            if self.calls >= self.max_calls:
                self.aborted = True
                raise BudgetError(f"MAX_CALLS={self.max_calls} reached")
            self.calls += 1            # reserve the slot before the slow call
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=TEMPERATURE,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens)
                text = resp.choices[0].message.content or ""
                with self._lock:
                    if resp.usage:
                        self.in_tokens += resp.usage.prompt_tokens
                        self.out_tokens += resp.usage.completion_tokens
                    self.cache[h] = text
                    self._append_cache(h, prompt, text)
                return text, False
            except Exception as e:
                last_err = e
                time.sleep(min(2 ** attempt, 16))
        with self._lock:           # failed after retries: release the slot
            self.calls -= 1
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def complete_many(self, prompts, max_tokens=120, max_workers=16):
        """Concurrently complete a list of prompts; returns a list of
        (text, from_cache) in the SAME order. Cache hits are served without an API
        call. A BudgetError on any slot yields (None, False) for that slot instead
        of killing the whole batch."""
        results = [None] * len(prompts)

        def _one(item):
            idx, pr = item
            try:
                return idx, self.complete(pr, max_tokens=max_tokens)
            except BudgetError:
                return idx, (None, False)

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for idx, res in ex.map(_one, list(enumerate(prompts))):
                results[idx] = res
        return results

    def est_cost_usd(self):
        price = MODEL_PRICE.get(self.model, MODEL_PRICE["gpt-4o-mini"])
        return (self.in_tokens / 1000.0 * price["in_per_1k"]
                + self.out_tokens / 1000.0 * price["out_per_1k"])


# ---------------------------------------------------------------------------
# Personas (persona_richness knob)
# ---------------------------------------------------------------------------

def make_personas(n, persona_richness="demographic", seed=42):
    rng = random.Random(seed)
    personas = {}
    for i in range(n):
        p = {"id": i,
             "interest_topic": rng.choice(TOPICS),
             "leaning": rng.choice(LEANINGS)}
        if persona_richness in ("demographic", "rich"):
            p["age_group"] = rng.choice(AGE_GROUPS)
        if persona_richness == "rich":
            p["openness"] = rng.choice(OPENNESS)
        personas[i] = p
    return personas


def persona_summary(p, persona_richness="demographic"):
    if persona_richness == "none":
        return f"Agent {p['id']}"
    base = f"Agent {p['id']}: interested in {p['interest_topic']}, group {p['leaning']}"
    if persona_richness in ("demographic", "rich") and "age_group" in p:
        base += f", age {p['age_group']}"
    if persona_richness == "rich" and "openness" in p:
        base += f", openness {p['openness']}"
    return base


PROMPT_TEMPLATES = {
    "friendship": (
        "You are {self_summary}.\n"
        "You are choosing new FRIENDS based on shared personal interests and group.\n"
        "Here are candidate people:\n{candidates}\n"
        "Reply with ONLY a JSON list of the agent id numbers you would befriend "
        "(choose 1 to 3, prefer people similar to you). Example: [3, 7]"
    ),
    "professional": (
        "You are {self_summary}.\n"
        "You are choosing new PROFESSIONAL collaborators. For work, you value "
        "complementary skills and diverse perspectives more than similarity.\n"
        "Here are candidate people:\n{candidates}\n"
        "Reply with ONLY a JSON list of the agent id numbers you would collaborate "
        "with (choose 1 to 3). Example: [3, 7]"
    ),
}


def parse_ids(text, valid_ids):
    out = []
    for tok in re.findall(r"-?\d+", text):
        try:
            v = int(tok)
        except ValueError:
            continue
        if v in valid_ids and v not in out:
            out.append(v)
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _candidate_pool(node_ids, i, cand_k, rng, recommender, degree_so_far):
    others = [j for j in node_ids if j != i]
    if not recommender:
        return rng.sample(others, min(cand_k, len(others)))
    # recommender: bias candidate exposure toward high-degree nodes
    weights = np.array([degree_so_far.get(j, 0) + 1.0 for j in others], dtype=float)
    weights = weights / weights.sum()
    k = min(cand_k, len(others))
    chosen = list(np.random.RandomState(rng.randint(0, 2**31 - 1)).choice(
        len(others), size=k, replace=False, p=weights))
    return [others[c] for c in chosen]


def run_gabm(client, n=40, rounds=4, cand_k=6, seed=42,
             persona_richness="demographic", recommender=False,
             layers=("friendship", "professional")):
    """Run the GABM. Returns (layer_graphs dict, personas, meta).

    1 call / agent / round / layer => n*rounds*len(layers) calls. On BudgetError
    returns the partial graphs built so far (meta['completed']=False).
    """
    rng = random.Random(seed)
    personas = make_personas(n, persona_richness=persona_richness, seed=seed)
    node_ids = list(personas.keys())
    layer_graphs = {ly: nx.Graph() for ly in layers}
    for ly in layers:
        layer_graphs[ly].add_nodes_from(node_ids)
        for i in node_ids:
            for k, v in personas[i].items():
                if k != "id":
                    layer_graphs[ly].nodes[i][k] = v

    meta = {"n": n, "rounds": rounds, "cand_k": cand_k, "seed": seed,
            "layers": list(layers), "temperature": TEMPERATURE,
            "model": client.model, "persona_richness": persona_richness,
            "recommender": recommender, "completed": True,
            "rounds_completed": 0, "calls_at_abort": None}

    degree_so_far = {i: 0 for i in node_ids}
    try:
        for r in range(rounds):
            order = node_ids[:]
            rng.shuffle(order)
            for ly in layers:
                # Build every agent's candidate pool + prompt up front using the
                # degree snapshot at the start of this (round, layer) batch, then
                # dispatch all calls CONCURRENTLY. The recommender thus conditions
                # on cross-round/cross-layer degree accrual (snapshot per batch)
                # rather than strict within-batch sequential accrual -- a
                # deliberate, documented design choice that enables parallelism.
                cand_lists, prompts = [], []
                for i in order:
                    cand = _candidate_pool(node_ids, i, cand_k, rng,
                                           recommender, degree_so_far)
                    block = "\n".join(persona_summary(personas[c], persona_richness)
                                      for c in cand)
                    prompts.append(PROMPT_TEMPLATES[ly].format(
                        self_summary=persona_summary(personas[i], persona_richness),
                        candidates=block))
                    cand_lists.append(cand)
                outs = client.complete_many(prompts)
                budget_hit = False
                for i, cand, out in zip(order, cand_lists, outs):
                    text = out[0]
                    if text is None:        # budget exhausted for this slot
                        budget_hit = True
                        continue
                    for j in parse_ids(text, set(cand)):
                        layer_graphs[ly].add_edge(i, j)
                        degree_so_far[i] = degree_so_far.get(i, 0) + 1
                        degree_so_far[j] = degree_so_far.get(j, 0) + 1
                if budget_hit:
                    raise BudgetError("MAX_CALLS reached mid-batch")
            meta["rounds_completed"] = r + 1
    except BudgetError as e:
        meta["completed"] = False
        meta["calls_at_abort"] = client.calls
        meta["abort_reason"] = str(e)

    return layer_graphs, personas, meta
