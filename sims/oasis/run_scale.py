#!/usr/bin/env python3
"""
OASIS at platform scale for E4 (2026-09-25).

N agents on the default Twitter platform of OASIS 0.2.5 (twhin-bert
recommender, default action set, default agent memory) driven by gpt-4o-mini,
with random activation: at each of T timesteps every agent acts with
probability P. Profiles: the 121 anonymized bios of the pilot
(anonymous_topic_200_1h/False_Business_0) plus LLM-generated bios in the same
format, as in OASIS's own large-scale runs; generated once and cached in
data/profiles_scale.csv.

Budget. Every OpenAI call is metered from the usage fields of the API
responses. All processes of the day share one ledger (results/token_ledger.jsonl);
a call is refused once the day's total reaches DAY_CAP, and a timestep is not
started when the projected total after it would exceed PLAN_CAP. The
projection uses the measured cost of an agent's k-th action,
c(k) = a + b k (the default memory makes it grow with k), refitted after
every step.

Modes (run in the isolated .venv, Python 3.11 + camel-oasis):
  --calibrate                 24 real profiles, 3 steps, all agents active
  --generate-profiles N       cache N profiles (121 real + N-121 generated)
  --run N T P [--seed S]      the simulation; DB -> results/twitter_scale.db
"""
import os, sys, json, math, time, random, asyncio, argparse, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("OPENAI_KEY=") and "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY not set from .env"

HERE = Path(__file__).resolve().parent
RES = HERE / "results"; RES.mkdir(exist_ok=True)
LEDGER = RES / "token_ledger.jsonl"
PILOT_PROFILES = HERE / "data" / "profile_200.csv"
SCALE_PROFILES = HERE / "data" / "profiles_scale.csv"
DAY_CAP = int(os.environ.get("OASIS_DAY_CAP", "9600000"))     # hard: no call once the day's total reaches it
PLAN_CAP = int(os.environ.get("OASIS_PLAN_CAP", "9300000"))   # soft: no timestep whose projection crosses it
MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Token meter (installed before any client exists)
# ---------------------------------------------------------------------------
from openai.resources.chat import completions as _cc   # noqa: E402

METER = {"prompt": 0, "completion": 0, "calls": 0, "refused": 0}
TODAY = datetime.date.today().isoformat()


PROC = f"{os.getpid()}-{datetime.datetime.now():%H%M%S}"


def ledger_today():
    """Tokens spent today by earlier processes: every entry carries its process's cumulative
    total, so the day's total is the sum over processes of their largest entry (a process
    killed before its final entry is still counted up to its last step)."""
    best = {}
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("date") == TODAY:
                best[r.get("proc", r.get("ts"))] = max(best.get(r.get("proc", r.get("ts")), 0), int(r.get("tokens", 0)))
    return sum(best.values())


BASE = ledger_today()            # tokens spent today by earlier processes


def used():
    return BASE + METER["prompt"] + METER["completion"]


class TokenCap(Exception):
    pass


_orig_async = _cc.AsyncCompletions.create


async def _metered_async(self, *args, **kwargs):
    if used() >= DAY_CAP:
        METER["refused"] += 1
        raise TokenCap(f"daily token cap {DAY_CAP} reached")
    resp = await _orig_async(self, *args, **kwargs)
    u = getattr(resp, "usage", None)
    if u is not None:
        METER["prompt"] += int(u.prompt_tokens or 0)
        METER["completion"] += int(u.completion_tokens or 0)
    METER["calls"] += 1
    return resp


_cc.AsyncCompletions.create = _metered_async


def ledger_write(tag, extra=None):
    rec = {"date": TODAY, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "proc": PROC, "tag": tag,
           "tokens": METER["prompt"] + METER["completion"], "prompt": METER["prompt"],
           "completion": METER["completion"], "calls": METER["calls"], "refused": METER["refused"]}
    if extra:
        rec.update(extra)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def log(msg):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(RES / "scale_run_log.txt", "a") as fh:
        fh.write(line + "\n")


import pandas as pd                                                    # noqa: E402
from oasis import (ActionType, LLMAction, ManualAction, DefaultPlatformType,  # noqa: E402
                   generate_twitter_agent_graph, make)
from camel.models import ModelFactory                                  # noqa: E402
from camel.types import ModelPlatformType, ModelType                   # noqa: E402

SEED_POSTS = [
    "The new city budget cuts public transport again. Who is this supposed to help?",
    "Just shipped our first open-source release after two years of work.",
    "That final minute of the match was unbelievable.",
    "Study: four-day work weeks did not hurt productivity in the pilot firms.",
    "Interest rates are staying high longer than anyone expected.",
    "Our school finally got funding for a science lab.",
    "Hot take: most AI demos are cherry-picked.",
    "Heat records broken again this summer in half the country.",
    "New album dropped at midnight and it is already on repeat.",
    "Local elections next week. Please check your polling station.",
    "Hospitals are still short of nurses three years later.",
    "Remote work: net positive or net negative for teams?",
    "The museum reopened with a stunning new wing.",
    "Food prices at the market doubled since last year.",
    "Big tech layoffs keep coming. Is the startup scene next?",
    "Trying to read one book a month this year. Recommendations?",
    "The court ruling on data privacy is a big deal for everyone.",
    "Cycling lanes changed my commute completely.",
    "Vaccination rates are dropping in some regions and doctors are worried.",
    "Housing is the defining issue for anyone under 35.",
    "Our team won the regional robotics competition!",
    "The streaming price increases are getting ridiculous.",
    "Farmers are protesting outside parliament today.",
    "Quantum computing hype versus reality: where are we actually?",
]
FOCI = ["politics and public policy", "technology and startups", "sports", "music and entertainment",
        "science and health", "business and finance", "education and teaching", "local news and community",
        "arts, books and culture", "gaming and internet culture", "climate and the environment",
        "food, travel and lifestyle", "law, justice and human rights", "religion, philosophy and ethics",
        "parenting and family life", "fashion and beauty", "journalism and media", "cars, transport and cities"]


def make_model():
    return ModelFactory.create(model_platform=ModelPlatformType.OPENAI, model_type=ModelType.GPT_4O_MINI,
                               max_retries=8)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

async def generate_profiles(n_total, seed=7):
    import openai, re
    real = pd.read_csv(PILOT_PROFILES)
    rng = random.Random(seed)
    client = openai.AsyncOpenAI(max_retries=8)
    examples = [str(d) for d in real["description"].dropna().tolist()]
    need = n_total - len(real)
    users, seen = [], set(real["username"].astype(str))
    batch = 0
    while len(users) < need:
        focus = FOCI[batch % len(FOCI)]; batch += 1
        ex = "\n".join(f"- {e}" for e in rng.sample(examples, 8))
        prompt = (f"Here are real Twitter bios, for style only:\n{ex}\n\n"
                  f"Write 25 new, distinct Twitter users who mostly post about {focus}. Vary country, age, "
                  f"gender, occupation, political leaning and tone; some are ordinary people, some professionals. "
                  f"For each give a username (6-15 characters, letters, digits or underscore) and a bio of one or "
                  f"two sentences in the style of the examples. Return JSON: "
                  f'{{"users": [{{"username": "...", "bio": "..."}}]}}')
        r = await client.chat.completions.create(model=MODEL, temperature=1.0, max_tokens=2500,
                                                 response_format={"type": "json_object"},
                                                 messages=[{"role": "user", "content": prompt}])
        try:
            items = json.loads(r.choices[0].message.content).get("users", [])
        except Exception:
            items = []
        for it in items:
            u = re.sub(r"[^A-Za-z0-9_]", "", str(it.get("username", "")))[:15]
            b = str(it.get("bio", "")).strip()
            if len(u) >= 4 and b and u.lower() not in seen:
                seen.add(u.lower()); users.append((u, b, focus))
        log(f"profiles: batch {batch} ({focus}) -> {len(users)}/{need}; tokens {used()}")
    users = users[:need]
    rows = [{"username": str(r.username), "description": str(r.description), "source": "oasis_pilot", "focus": ""}
            for r in real.itertuples()]
    rows += [{"username": u, "description": b, "source": "generated", "focus": f} for u, b, f in users]
    rng.shuffle(rows)
    df = pd.DataFrame(rows)
    df.insert(0, "user_id", range(len(df)))
    df.insert(1, "name", [f"user_{i}" for i in range(len(df))])
    df["following_agentid_list"] = "[]"; df["previous_tweets"] = "[]"; df["user_char"] = df["description"]
    df = df[["user_id", "name", "username", "following_agentid_list", "previous_tweets", "user_char", "description", "source", "focus"]]
    df.to_csv(SCALE_PROFILES)
    log(f"wrote {SCALE_PROFILES} ({len(df)} profiles: {len(real)} pilot + {len(users)} generated)")


# ---------------------------------------------------------------------------
# Simulation with step planner
# ---------------------------------------------------------------------------

def fit_cost(steps, prior):
    """Least squares for step_cost = a * n_active + b * sum_k (k = earlier actions of each active agent)."""
    if len(steps) < 2 or len({s["sum_k"] for s in steps}) < 2:
        if steps:
            s = steps[-1]; a0, b0 = prior
            return (max((s["cost"] - b0 * s["sum_k"]) / max(s["n_active"], 1), 1.0), b0)
        return prior
    import numpy as np
    X = np.array([[s["n_active"], s["sum_k"]] for s in steps], float); y = np.array([s["cost"] for s in steps], float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    return (max(a, 1.0), max(b, 0.0))


async def simulate(profile_csv, n, T, p, seed, db, tag, prior=(3000.0, 900.0), n_seed_posts=24, semaphore=48):
    df = pd.read_csv(profile_csv, index_col=0).iloc[:n].reset_index(drop=True)
    tmp = RES / f"profiles_{tag}.csv"; df.to_csv(tmp)
    if os.path.exists(db):
        os.remove(db)
    model = make_model()
    actions = ActionType.get_default_twitter_actions()
    agent_graph = await generate_twitter_agent_graph(str(tmp), model, actions)
    env = make(agent_graph=agent_graph, platform=DefaultPlatformType.TWITTER, database_path=db, semaphore=semaphore)
    await env.reset()
    agents = [a for _, a in env.agent_graph.get_agents()]
    rng = random.Random(seed)
    log(f"[{tag}] agents={len(agents)} T={T} P={p} seed={seed}; tokens used today before start: {used()}")
    seeders = rng.sample(agents, min(n_seed_posts, len(agents)))
    await env.step({a: ManualAction(action_type=ActionType.CREATE_POST, action_args={"content": c})
                    for a, c in zip(seeders, SEED_POSTS)})
    k = {a.social_agent_id: 0 for a in agents}
    steps, (a_hat, b_hat) = [], prior
    t0 = time.time(); stopped = None
    for t in range(T):
        active = [a for a in agents if rng.random() < p]
        sum_k = sum(k[a.social_agent_id] for a in active)
        proj = 1.15 * (a_hat * len(active) + b_hat * sum_k)
        if used() + proj > PLAN_CAP:
            stopped = f"step {t + 1}: projected {used() + proj:.0f} > plan cap {PLAN_CAP}"
            log(f"[{tag}] STOP before {stopped}"); break
        before = used(); ts = time.time()
        await env.step({a: LLMAction() for a in active})
        cost = used() - before
        steps.append({"t": t + 1, "n_active": len(active), "sum_k": sum_k, "cost": cost, "secs": round(time.time() - ts, 1),
                      "projected": round(proj), "refused_total": METER["refused"]})
        for a in active:
            k[a.social_agent_id] += 1
        a_hat, b_hat = fit_cost(steps, prior)
        ledger_write(f"{tag}_step{t + 1}", {"partial": True})
        log(f"[{tag}] step {t + 1}/{T}: active {len(active)}, cost {cost} (proj {proj:.0f}), used today {used()}, "
            f"fit a={a_hat:.0f} b={b_hat:.0f}, {time.time() - ts:.0f}s")
        if METER["refused"]:
            stopped = f"step {t + 1}: hard cap refused {METER['refused']} calls"; log(f"[{tag}] STOP: {stopped}"); break
    await env.close()
    summary = {"tag": tag, "n": len(agents), "T": T, "p": p, "seed": seed, "db": str(db), "steps": steps,
               "stopped": stopped, "fit": {"a": a_hat, "b": b_hat}, "secs": round(time.time() - t0),
               "actions_per_agent": {"mean": sum(k.values()) / len(k), "max": max(k.values())},
               "meter": dict(METER), "used_today_after": used()}
    (RES / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    return summary


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--generate-profiles", type=int, default=0)
    ap.add_argument("--run", nargs=3, metavar=("N", "T", "P"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prior", nargs=2, type=float, default=[3000.0, 900.0])
    args = ap.parse_args()
    log(f"== run_scale {sys.argv[1:]}; day cap {DAY_CAP}, plan cap {PLAN_CAP}, used today {used()} ==")
    try:
        if args.calibrate:
            s = await simulate(PILOT_PROFILES, 24, 3, 1.0, args.seed, str(RES / "twitter_calibration.db"), "calibration", n_seed_posts=6)
            log(f"calibration: {json.dumps(s['steps'])}; fit a={s['fit']['a']:.0f} b={s['fit']['b']:.0f}")
        if args.generate_profiles:
            await generate_profiles(args.generate_profiles)
        if args.run:
            n, T, p = int(args.run[0]), int(args.run[1]), float(args.run[2])
            s = await simulate(SCALE_PROFILES, n, T, p, args.seed, str(RES / "twitter_scale.db"), "scale", prior=tuple(args.prior))
            log(f"scale run: steps {len(s['steps'])}/{T}, stopped={s['stopped']}, used today {s['used_today_after']}")
    finally:
        rec = ledger_write("process_total", {"argv": sys.argv[1:]})
        log(f"process tokens {rec['tokens']} (calls {rec['calls']}, refused {rec['refused']}); used today {used()}")


if __name__ == "__main__":
    asyncio.run(main())
