"""2-call smoke test: confirm the OpenAI API works end to end before the full run."""
import sys
from llm_gabm import LLMClient, make_personas, persona_summary, PROMPT_TEMPLATES, parse_ids


def main():
    client = LLMClient(max_calls=2)
    personas = make_personas(6, seed=42)
    ids = list(personas.keys())
    ok = 0
    for k, ly in enumerate(["friendship", "professional"]):
        i = ids[k]
        cand = [c for c in ids if c != i][:5]
        block = "\n".join(persona_summary(personas[c]) for c in cand)
        prompt = PROMPT_TEMPLATES[ly].format(
            self_summary=persona_summary(personas[i]), candidates=block)
        text, cached = client.complete(prompt)
        chosen = parse_ids(text, set(cand))
        print(f"[{ly}] cached={cached} reply={text!r} parsed={chosen}")
        ok += 1
    print(f"SMOKE OK: {ok} prompts processed, api_calls={client.calls}, "
          f"cache_hits={client.cache_hits}, est_cost=${client.est_cost_usd():.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
