#!/usr/bin/env python3
"""
E0b: Bootstrap distribution of the two-layer CS-Aarhus real-vs-real floor, and
probabilistic (rather than binary) PASS/FAIL verdicts for the E4 GABM cells.

Motivation (reviewer blocker B3). The operative PASS bar in E4 is the
real-vs-real floor on the CS-Aarhus two-layer construction, but it was computed
from a SINGLE random node split (one seed) and reported as a point
(S1=10.52, S2=3.11, S3=0.26). At n=61 that point is a high-variance estimate,
so near-boundary verdicts (e.g. demographic/on S1=10.8) are not robust.

This script re-runs the exact floor construction of run_e4.compute_sandwich
over many random splits to obtain the floor DISTRIBUTION per component, then
expresses each GABM cell as a probabilistic verdict:

    FAIL-confidence  c_j = P( cell value_j  >  floor_j )
                         = fraction of bootstrap floor draws below the value.

A component PASSES iff its value does not exceed the floor, so c_j is the
posterior confidence of a FAIL given floor sampling uncertainty. We label a
cell INCONCLUSIVE when the value lies inside the floor's central interval
(0.05 < c < 0.95) and FAIL/ PASS only outside it.

Deterministic; no LLM calls. Reuses run_e4 helpers verbatim so the floor
matches the published sandwich exactly at the reference seed.
"""
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
import run_e4 as E4          # import-safe: main() is guarded
from sfp import floor as F, metrics as M

N_BOOT = 150                 # number of random splits for the floor distribution
N_NULL = 60                  # inner null ensemble per floor draw (standardization)
BASE_SEED = 7000             # disjoint from run_e4's SEED=42 family
OUT = os.path.join(os.path.dirname(__file__), "results", "calibration")


def floor_once(real_layers, real_nodes, ref_cover, seed):
    """One real-vs-real floor draw (S1,S2,S3) on the two-layer target.
    Mirrors the real_vs_real block of run_e4.compute_sandwich, but seeded."""
    # S1: mean single-layer D_phi over both layers and SINGLE_FUNCS
    s1_per = []
    for ly, G in real_layers.items():
        rr = F.real_vs_real_single(G, attr=None, split="node", seed=seed,
                                   n_null=N_NULL, null_sampler="config")
        for k in E4.SINGLE_FUNCS:
            v = rr[k]["D_phi"]
            if np.isfinite(v):
                s1_per.append(v)
    s1 = float(np.nanmean(s1_per)) if s1_per else float("nan")
    # S2: multiplex Frobenius-gap floor
    mx = F.real_vs_real_multiplex(real_layers, real_nodes, seed=seed, n_null=N_NULL)
    s2 = float(mx["S2_standardized"])
    # S3: split-half community overlap on friendship layer vs reference cover
    a, b = F.random_node_split(real_nodes, seed=seed)
    GA = real_layers["friendship"].subgraph(a).copy()
    s3 = float(M.community_overlap_S3(GA, ref_cover, list(GA.nodes()),
                                      method="greedy", seed=seed)["S3"])
    return s1, s2, s3


def quantiles(x):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    q = lambda p: float(np.quantile(x, p))
    return {"n": int(x.size), "median": q(.5), "mean": float(x.mean()),
            "q05": q(.05), "q25": q(.25), "q75": q(.75), "q95": q(.95),
            "raw": [float(v) for v in x]}


def fail_confidence(value, floor_raw):
    """P(value > floor) under the bootstrap floor distribution."""
    f = np.asarray(floor_raw, float)
    return float(np.mean(value > f))


def verdict_label(c):
    if c >= 0.95:
        return "FAIL"
    if c <= 0.05:
        return "PASS"
    return "INCONCLUSIVE"


def load_cell_means(csv_path):
    """Mean S1/S2/S3 per (richness, recommender) cell over seeds, from profiles.csv."""
    import csv
    rows = list(csv.DictReader(open(csv_path)))
    cells = {}
    for r in rows:
        key = (r["richness"], r["recommender"])
        cells.setdefault(key, {"S1": [], "S2": [], "S3": []})
        for k in ("S1", "S2", "S3"):
            try:
                cells[key][k].append(float(r[k]))
            except (KeyError, ValueError):
                pass
    out = []
    order = {"none": 0, "demographic": 1, "rich": 2}
    for (rich, rec), d in sorted(cells.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        out.append({"richness": rich, "recommender": rec,
                    "S1": float(np.mean(d["S1"])), "S2": float(np.mean(d["S2"])),
                    "S3": float(np.mean(d["S3"]))})
    return out


def main():
    print("== building CS-Aarhus two-layer target (reusing run_e4) ==", flush=True)
    real_layers, real_nodes = E4.build_aarhus_2layer()
    ref_cover = M.detect_communities(real_layers["friendship"], method="greedy", seed=E4.SEED)
    print(f"   friendship={real_layers['friendship'].number_of_edges()} edges, "
          f"professional={real_layers['professional'].number_of_edges()} edges, "
          f"n={len(real_nodes)}, ref communities={len(ref_cover)}", flush=True)

    print(f"== bootstrapping real-vs-real floor over {N_BOOT} splits ==", flush=True)
    S1f, S2f, S3f = [], [], []
    for b in range(N_BOOT):
        s1, s2, s3 = floor_once(real_layers, real_nodes, ref_cover, BASE_SEED + b)
        S1f.append(s1); S2f.append(s2); S3f.append(s3)
        if (b + 1) % 25 == 0:
            print(f"   {b+1}/{N_BOOT}  running medians: "
                  f"S1={np.nanmedian(S1f):.2f} S2={np.nanmedian(S2f):.2f} "
                  f"S3={np.nanmedian(S3f):.3f}", flush=True)

    floor_dist = {"S1": quantiles(S1f), "S2": quantiles(S2f), "S3": quantiles(S3f),
                  "n_boot": N_BOOT, "n_null": N_NULL, "base_seed": BASE_SEED}

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "floor_bootstrap.json"), "w") as fh:
        json.dump(floor_dist, fh, indent=2)
    print("\n== floor distribution (two-layer GABM PASS bar) ==")
    for c in ("S1", "S2", "S3"):
        q = floor_dist[c]
        print(f"   {c}: median={q['median']:.3f}  q05={q['q05']:.3f}  "
              f"q95={q['q95']:.3f}")

    print("\n== probabilistic GABM verdicts ==")
    cells = load_cell_means(os.path.join(os.path.dirname(__file__),
                                         "results", "gabm", "profiles.csv"))
    verdicts = []
    hdr = f"{'cell':18}" + "".join(f"{c+' val':>9}{c+' FAIL%':>10}{'':>3}" for c in ("S1","S2","S3"))
    print(hdr)
    for cell in cells:
        rec = {"richness": cell["richness"], "recommender": cell["recommender"]}
        line = f"{cell['richness']+'/'+cell['recommender']:18}"
        for c in ("S1", "S2", "S3"):
            val = cell[c]
            conf = fail_confidence(val, floor_dist[c]["raw"])
            lab = verdict_label(conf)
            rec[c] = {"value": val, "fail_confidence": conf, "verdict": lab}
            tag = {"FAIL": "F", "PASS": "P", "INCONCLUSIVE": "~"}[lab]
            line += f"{val:>9.2f}{100*conf:>9.0f}%{tag:>3}"
        verdicts.append(rec)
        print(line)

    with open(os.path.join(OUT, "..", "gabm", "verdicts_prob.json"), "w") as fh:
        json.dump({"floor_distribution": {c: {k: floor_dist[c][k]
                   for k in ("median", "q05", "q25", "q75", "q95")} for c in ("S1","S2","S3")},
                   "cells": verdicts}, fh, indent=2)
    print("\nwrote results/calibration/floor_bootstrap.json and "
          "results/gabm/verdicts_prob.json")


if __name__ == "__main__":
    main()
