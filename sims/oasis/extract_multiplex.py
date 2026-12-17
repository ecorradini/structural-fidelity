#!/usr/bin/env python3
"""
Extract a multiplex edge list from an OASIS Twitter-simulation SQLite DB.

Layers (user->user, undirected, deduped):
  follow  : follow table (follower_id -> followee_id); if empty, parsed from trace
  repost  : post.original_post_id -> original author (reposter -> author)
  quote   : QUOTE_POST (post with original_post_id AND quote_content) -> author
  like    : like.post_id -> post author (liker -> author)

Writes <out>/<layer>.edges (one "u v" per line) + <out>/meta.json.
Usage: extract_multiplex.py [DB] [OUTDIR]  (defaults: the pilot, results/edges).
Uses only the stdlib so it runs anywhere (no SFP/camel deps).
"""
import os, sys, json, sqlite3
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "twitter_pilot.db")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results", "edges")


def undirected_edges(pairs):
    """Dedupe, drop self-loops, canonicalize undirected."""
    s = set()
    for u, v in pairs:
        if u is None or v is None or u == v:
            continue
        s.add((u, v) if u < v else (v, u))
    return sorted(s)


def main():
    if not os.path.exists(DB):
        sys.exit(f"DB not found: {DB}")
    os.makedirs(OUT, exist_ok=True)
    c = sqlite3.connect(DB)
    cur = c.cursor()

    # post_id -> author user_id
    author = {pid: uid for pid, uid in cur.execute("SELECT post_id, user_id FROM post")}

    # follow layer
    follow = list(cur.execute("SELECT follower_id, followee_id FROM follow"))
    if not follow:   # fall back to the action trace
        for uid, info in cur.execute("SELECT user_id, info FROM trace WHERE action='follow'"):
            try:
                tgt = json.loads(info).get("followee_id") if info else None
            except Exception:
                tgt = None
            if tgt is not None:
                follow.append((uid, int(tgt)))

    # repost / quote layers via original_post_id
    repost, quote = [], []
    for uid, orig, qtext in cur.execute(
            "SELECT user_id, original_post_id, quote_content FROM post "
            "WHERE original_post_id IS NOT NULL"):
        a = author.get(orig)
        (quote if qtext else repost).append((uid, a))

    # like layer: liker -> author of liked post
    like = [(uid, author.get(pid)) for uid, pid in
            cur.execute("SELECT user_id, post_id FROM like")]

    layers = {"follow": undirected_edges(follow),
              "repost": undirected_edges(repost),
              "quote": undirected_edges(quote),
              "like": undirected_edges(like)}
    # combined "interaction" layer = repost+quote+like (information sharing/endorsement)
    layers["interaction"] = undirected_edges(repost + quote + like)

    n_users = cur.execute("SELECT COUNT(*) FROM user").fetchone()[0]
    meta = {"db": DB, "n_users": n_users, "layers": {}}
    for name, edges in layers.items():
        path = os.path.join(OUT, f"{name}.edges")
        with open(path, "w") as f:
            for u, v in edges:
                f.write(f"{u} {v}\n")
        nodes = len({x for e in edges for x in e})
        meta["layers"][name] = {"edges": len(edges), "nodes": nodes}
        print(f"{name:12} edges={len(edges):5d} nodes={nodes:4d}")
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    c.close()
    print(f"\nwrote edge lists + meta to {OUT}")


if __name__ == "__main__":
    main()
