"""Minimal LLM generative agent-based model (GABM).

N~40 agents, each with persona (interest_topic, leaning). Over R rounds, each
agent is shown a small sample of candidate alters' persona summaries and asked
(gpt-4o-mini) which to befriend. Two layers elicited: 'friendship' and
'professional'. Result: a 2-layer simulated multiplex on the shared agent set.

Safety:
  - hard MAX_CALLS budget; abort gracefully, still returns partial graphs.
  - exponential-backoff retry per call.
  - response cache keyed by sha256(prompt) -> results/llm_cache.jsonl (no re-spend).
  - API key read from root .env (OPENAI_KEY=...), passed explicitly. Never printed.
"""
import os
import json
import time
import hashlib
import random
import re
import numpy as np
import networkx as nx
from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT_ENV = os.path.join(HERE, "..", "..", "..", ".env")
CACHE_PATH = os.path.join(HERE, "..", "results", "llm_cache.jsonl")

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.7
MODEL_PRICE = {"in_per_1k": 0.00015, "out_per_1k": 0.0006}  # gpt-4o-mini USD/1k tokens

TOPICS = ["sports", "politics", "tech", "art", "science"]
LEANINGS = ["A", "B"]


def read_key():
    with open(ROOT_ENV) as f:
        for line in f:
            line = line.strip()
            if line.startswith("OPENAI_KEY="):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                return v
    raise RuntimeError("OPENAI_KEY not found in .env")


def _prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


class LLMClient:
    def __init__(self, max_calls=1000):
        self.client = OpenAI(api_key=read_key())
        self.max_calls = max_calls
        self.calls = 0           # actual API calls spent (cache hits don't count)
        self.cache_hits = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.cache = {}
        self.aborted = False
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        if os.path.exists(CACHE_PATH):
            with open(CACHE_PATH) as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self.cache[rec["hash"]] = rec["response"]
                    except Exception:
                        pass

    def _append_cache(self, h, prompt, response):
        with open(CACHE_PATH, "a") as f:
            f.write(json.dumps({"hash": h, "prompt": prompt, "response": response}) + "\n")

    def complete(self, prompt):
        """Return (text, from_cache). Respects budget. Raises BudgetError if over cap."""
        h = _prompt_hash(prompt)
        if h in self.cache:
            self.cache_hits += 1
            return self.cache[h], True
        if self.calls >= self.max_calls:
            self.aborted = True
            raise BudgetError(f"MAX_CALLS={self.max_calls} reached")
        # retry with exponential backoff
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=MODEL,
                    temperature=TEMPERATURE,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=120,
                )
                self.calls += 1
                text = resp.choices[0].message.content or ""
                if resp.usage:
                    self.in_tokens += resp.usage.prompt_tokens
                    self.out_tokens += resp.usage.completion_tokens
                self.cache[h] = text
                self._append_cache(h, prompt, text)
                return text, False
            except Exception as e:
                last_err = e
                time.sleep(min(2 ** attempt, 16))
        raise RuntimeError(f"LLM call failed after retries: {last_err}")

    def est_cost_usd(self):
        return (self.in_tokens / 1000.0 * MODEL_PRICE["in_per_1k"]
                + self.out_tokens / 1000.0 * MODEL_PRICE["out_per_1k"])


class BudgetError(Exception):
    pass


def make_personas(n, seed=42):
    rng = random.Random(seed)
    personas = {}
    for i in range(n):
        personas[i] = {
            "id": i,
            "interest_topic": rng.choice(TOPICS),
            "leaning": rng.choice(LEANINGS),
        }
    return personas


def persona_summary(p):
    return f"Agent {p['id']}: interested in {p['interest_topic']}, group {p['leaning']}"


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
    """Extract integer ids from an LLM reply; keep only those in valid_ids."""
    nums = re.findall(r"-?\d+", text)
    out = []
    for tok in nums:
        try:
            v = int(tok)
        except ValueError:
            continue
        if v in valid_ids and v not in out:
            out.append(v)
    return out


def run_gabm(client, n=40, rounds=4, cand_k=6, seed=42, layers=("friendship", "professional")):
    """Run the GABM. Returns (layer_graphs dict, personas, meta).

    1 call / agent / round / layer. n=40,R=4,L=2 => 320 calls (<=1000).
    On BudgetError, returns partial graphs built so far.
    """
    rng = random.Random(seed)
    personas = make_personas(n, seed=seed)
    node_ids = list(personas.keys())
    layer_graphs = {ly: nx.Graph() for ly in layers}
    for ly in layers:
        layer_graphs[ly].add_nodes_from(node_ids)
        for i in node_ids:
            layer_graphs[ly].nodes[i]["leaning"] = personas[i]["leaning"]
            layer_graphs[ly].nodes[i]["interest_topic"] = personas[i]["interest_topic"]

    meta = {"n": n, "rounds": rounds, "cand_k": cand_k, "seed": seed,
            "layers": list(layers), "temperature": TEMPERATURE, "model": MODEL,
            "prompt_templates": PROMPT_TEMPLATES, "topics": TOPICS, "leanings": LEANINGS,
            "completed": True, "rounds_completed": 0, "calls_at_abort": None}

    try:
        for r in range(rounds):
            order = node_ids[:]
            rng.shuffle(order)
            for ly in layers:
                for i in order:
                    others = [j for j in node_ids if j != i]
                    cand = rng.sample(others, min(cand_k, len(others)))
                    cand_block = "\n".join(persona_summary(personas[c]) for c in cand)
                    prompt = PROMPT_TEMPLATES[ly].format(
                        self_summary=persona_summary(personas[i]),
                        candidates=cand_block)
                    text, _ = client.complete(prompt)
                    chosen = parse_ids(text, set(cand))
                    for j in chosen:
                        layer_graphs[ly].add_edge(i, j)
            meta["rounds_completed"] = r + 1
    except BudgetError as e:
        meta["completed"] = False
        meta["calls_at_abort"] = client.calls
        meta["abort_reason"] = str(e)

    return layer_graphs, personas, meta
