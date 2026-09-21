#!/usr/bin/env python3
"""
OASIS cheap pilot (B1): run a small native OASIS Twitter simulation and write
its social graph to SQLite, so the SFP can be applied to a genuine LLM-agent
system's output (not just the white-box GABM). This validates the
OASIS -> SQLite -> multiplex -> SFP pipeline end to end before any larger run.

~121 agents (anonymous_topic_200_1h/False_Business_0 profile), gpt-4o-mini,
default Twitter actions (CREATE_POST/LIKE_POST/REPOST/FOLLOW/QUOTE_POST). A few
seed posts then several all-agent LLM steps. Output DB -> results/twitter_pilot.db.

Runs in the isolated .venv (Python 3.11 + camel-oasis); the SFP pipeline reads
only the exported edge lists, so the two environments never share deps.
"""
import os, sys, asyncio, time
from pathlib import Path

# --- load the OpenAI key from the repo-root .env (stored as OPENAI_KEY) -------
ROOT = Path(__file__).resolve().parents[3]
for line in (ROOT / ".env").read_text().splitlines():
    line = line.strip()
    if line.startswith("OPENAI_KEY=") and "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
assert os.environ.get("OPENAI_API_KEY"), "OPENAI_API_KEY not set from .env"

import oasis
from oasis import (ActionType, LLMAction, ManualAction, DefaultPlatformType,
                   generate_twitter_agent_graph, make)
from camel.models import ModelFactory
from camel.types import ModelPlatformType, ModelType

HERE = Path(__file__).resolve().parent
PROFILE = str(HERE / "data" / "profile_200.csv")
DB = str(HERE / "results" / "twitter_pilot.db")
N_STEPS = 4


async def main():
    os.makedirs(HERE / "results", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)                      # OASIS appends; start from a clean DB
    t0 = time.time()
    model = ModelFactory.create(model_platform=ModelPlatformType.OPENAI,
                                model_type=ModelType.GPT_4O_MINI)
    actions = ActionType.get_default_twitter_actions()
    print(f"actions: {[a.name for a in actions]}", flush=True)
    agent_graph = await generate_twitter_agent_graph(PROFILE, model, actions)
    env = make(agent_graph=agent_graph, platform=DefaultPlatformType.TWITTER,
               database_path=DB)
    await env.reset()
    agents = [a for _, a in env.agent_graph.get_agents()]
    print(f"agents={len(agents)} initial_follow_edges={env.agent_graph.get_num_edges()}",
          flush=True)

    # seed a little content so there is something to like/repost/quote
    seeds = ["Excited about the new product launch this week!",
             "Markets are shifting fast this quarter — thoughts?",
             "Remote work: net positive or net negative for teams?"]
    seed_actions = {agents[i]: ManualAction(action_type=ActionType.CREATE_POST,
                                            action_args={"content": c})
                    for i, c in enumerate(seeds)}
    await env.step(seed_actions)
    print(f"seeded {len(seeds)} posts", flush=True)

    for t in range(N_STEPS):
        await env.step({a: LLMAction() for a in agents})
        print(f"step {t+1}/{N_STEPS} done ({time.time()-t0:.0f}s)", flush=True)

    await env.close()
    print(f"DONE in {time.time()-t0:.0f}s; db -> {DB}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
