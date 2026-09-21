"""smoke.py -- tiny exercises of every sfp module. Run: python -m sfp.smoke

Exercises metrics, nulls, baselines, classical, cmsbm, rewire, floor, data on
tiny inputs, plus EXACTLY 2 LLM calls for gabm (smoke-budget). Prints PASS/FAIL
per module and a final SMOKE OK / SMOKE FAIL line. Seed 42 throughout.

Set env SFP_SMOKE_NO_LLM=1 to skip the 2 live LLM calls (everything else runs).
Set env SFP_SMOKE_NO_NET=1 to skip downloader-dependent datasets (aarhus still
loads from the already-present local copy).
"""
import os
import sys
import traceback
import numpy as np
import networkx as nx

from . import metrics as M
from . import nulls as N
from . import baselines as B
from . import classical as CL
from . import cmsbm as C
from . import rewire as R
from . import floor as F
from . import data as D

SEED = 42
results = {}


def check(name, fn):
    try:
        fn()
        results[name] = "PASS"
        print(f"[PASS] {name}")
    except Exception as e:
        results[name] = f"FAIL: {e}"
        print(f"[FAIL] {name}: {e}")
        traceback.print_exc()


# ---------------------------------------------------------------------------
def t_metrics():
    G = nx.karate_club_graph()
    assert np.isfinite(M.degree_assortativity(G))
    assert np.isfinite(M.attribute_assortativity(G, "club"))
    assert np.isfinite(M.friendship_paradox_beta(G))
    assert np.isfinite(M.algebraic_connectivity(G, seed=SEED))
    assert np.isfinite(M.molloy_reed_pc(G))
    # multiplex on two tiny layers over shared nodes
    nodes = list(range(8))
    L1 = nx.cycle_graph(8); L2 = nx.path_graph(8)
    layers = {"a": L1, "b": L2}
    rho = M.interlayer_degree_correlation(layers, nodes)
    rx = M.cross_layer_assortativity(layers, nodes)
    ov = M.edge_overlap_jaccard(layers)
    assert "a|b" in rho and "a|b" in rx and "a|b" in ov
    s2 = M.S2_aggregate(layers, layers, nodes, nodes)
    assert s2 == 0.0 or np.isfinite(s2)  # identical -> 0
    # community S3
    cover = M.detect_communities(G, method="greedy", seed=SEED)
    res = M.community_overlap_S3(G, cover, list(G.nodes()), seed=SEED)
    assert np.isfinite(res["S3"])
    # divergence + threshold
    d = M.standardized_divergence(0.5, 0.2, 0.1)
    assert abs(d - 3.0) < 1e-9
    t = M.empirical_quantile_threshold([0.1, 0.2, 0.3, 0.4], 0.25, 0.1)
    assert np.isfinite(t)


def t_nulls():
    G = nx.karate_club_graph()
    cm = N.config_model_sample(G, SEED)
    # config model collapses parallel/self edges -> degree sum cannot exceed original
    assert cm.number_of_nodes() == G.number_of_nodes()
    assert sum(d for _, d in cm.degree()) <= sum(d for _, d in G.degree())
    sw = N.double_edge_swap_sample(G, SEED, n_swaps_factor=2)
    assert sorted(d for _, d in sw.degree()) == sorted(d for _, d in G.degree())
    dk = N.double_edge_swap_sample(G, SEED, n_swaps_factor=2, preserve_assortativity=True)
    assert sorted(d for _, d in dk.degree()) == sorted(d for _, d in G.degree())
    nodes = list(range(8))
    layers = {"a": nx.cycle_graph(8), "b": nx.path_graph(8)}
    sh = N.layer_shuffle_sample(layers, nodes, SEED)
    assert sorted(d for _, d in sh["b"].degree()) == sorted(d for _, d in layers["b"].degree())
    ens = N.ensemble_single(G, attr="club", n_samples=5, base_seed=SEED)
    s = N.summarize(ens["r_deg"])
    assert s["n_finite"] >= 1 and "q" in s
    mens = N.ensemble_multiplex(layers, nodes, n_samples=5, base_seed=SEED)
    assert len(mens) == 5


def t_baselines():
    G1 = nx.karate_club_graph()
    G2 = nx.erdos_renyi_graph(34, 0.1, seed=SEED)
    dm = B.degree_mmd(G1, G2)
    assert np.isfinite(dm["mmd2"])
    idgg = B.idgg_fidelity_score(G1, G2)
    assert np.isfinite(idgg["score"])
    ctl = B.control_mmd(G1, G2, seed=SEED)
    assert np.isfinite(ctl["mmd2"])


def t_classical():
    G = nx.karate_club_graph()
    model = CL.fit_dcsbm(G, method="greedy", seed=SEED)
    Gs = CL.sample_dcsbm(model, seed=SEED)
    assert Gs.number_of_nodes() == G.number_of_nodes()
    # correlated multiplex on a small cmsbm target
    layers, nodes, _ = C.sample_cmsbm(40, [[0.2, 0.05], [0.05, 0.2]], 0.6, seed=SEED)
    cm_model = CL.fit_correlated_multiplex(layers, nodes, seed=SEED)
    Ls, Ns, _ = CL.sample_correlated_multiplex(cm_model, seed=SEED)
    assert set(Ls.keys()) == {"layer1", "layer2"}


def t_cmsbm():
    pair = C.constant_degree_tau_pair(60)
    B_mat = pair["B"]
    Llo, Nlo, lat_lo = C.sample_cmsbm(60, B_mat, pair["tau_lo"], seed=SEED)
    Lhi, Nhi, lat_hi = C.sample_cmsbm(60, B_mat, pair["tau_hi"], seed=SEED)
    # expected degree identical by construction
    assert abs(C.expected_degree(60, B_mat) - pair["expected_degree"]) < 1e-9
    # tau-from-blocks recovers roughly
    t_lo = C.estimate_tau_from_blocks(lat_lo)
    t_hi = C.estimate_tau_from_blocks(lat_hi)
    assert t_hi > t_lo  # higher tau => more aligned blocks
    est = C.estimate_tau_from_rho(Lhi, Nhi, B=B_mat, n_calib=5, n_per=2, seed=SEED)
    assert "tau_hat" in est


def t_rewire():
    G = nx.barabasi_albert_graph(40, 2, seed=SEED)
    deg0 = sorted(d for _, d in G.degree())
    Ga = R.xbs_rewire(G, "assortative", seed=SEED)
    Gd = R.xbs_rewire(G, "disassortative", seed=SEED)
    assert sorted(d for _, d in Ga.degree()) == deg0
    assert sorted(d for _, d in Gd.degree()) == deg0
    # assortative push should raise r relative to disassortative push
    ra = M.degree_assortativity(Ga)
    rd = M.degree_assortativity(Gd)
    assert np.isfinite(ra) and np.isfinite(rd) and ra > rd
    ladder = R.assortativity_ladder(G, seed=SEED)
    assert len(ladder) == 3


def t_floor():
    G = nx.karate_club_graph()
    out = F.real_vs_real_single(G, attr="club", n_null=10, seed=SEED)
    assert "r_deg" in out and "D_phi" in out["r_deg"]
    layers, nodes, _ = C.sample_cmsbm(40, [[0.2, 0.05], [0.05, 0.2]], 0.6, seed=SEED)
    mf = F.real_vs_real_multiplex(layers, nodes, n_null=10, seed=SEED)
    assert "S2_standardized" in mf


def t_data():
    layers, nodes = D.load_aarhus()
    assert len(layers) == 5 and len(nodes) == 61
    if os.environ.get("SFP_SMOKE_NO_NET") == "1":
        print("    (skipping network downloads: SFP_SMOKE_NO_NET=1)")
        return
    lz, ln, attrs = D.load_lazega()
    assert len(lz) == 3 and len(ln) == 71
    # node attributes attached
    some = next(iter(lz.values()))
    assert "gender" in some.nodes[ln[0]]
    eu, en = D.load_euair()
    assert len(eu) >= 1 and len(en) > 100
    fao, fn = D.load_fao(top_layers=3)
    assert len(fao) == 3 and len(fn) > 100


def t_gabm():
    if os.environ.get("SFP_SMOKE_NO_LLM") == "1":
        print("    (skipping live LLM calls: SFP_SMOKE_NO_LLM=1)")
        return
    from . import gabm as Gm
    client = Gm.LLMClient(model=Gm.DEFAULT_MODEL, max_calls=2)
    personas = Gm.make_personas(6, persona_richness="rich", seed=SEED)
    ids = list(personas.keys())
    n_ok = 0
    for k, ly in enumerate(["friendship", "professional"]):
        i = ids[k]
        cand = [c for c in ids if c != i][:5]
        block = "\n".join(Gm.persona_summary(personas[c], "rich") for c in cand)
        prompt = Gm.PROMPT_TEMPLATES[ly].format(
            self_summary=Gm.persona_summary(personas[i], "rich"), candidates=block)
        text, cached = client.complete(prompt)
        parsed = Gm.parse_ids(text, set(cand))
        print(f"    [{ly}] cached={cached} parsed={parsed}")
        n_ok += 1
    assert n_ok == 2
    print(f"    api_calls={client.calls} cache_hits={client.cache_hits} "
          f"est_cost=${client.est_cost_usd():.6f}")


def main():
    np.random.seed(SEED)
    check("metrics", t_metrics)
    check("nulls", t_nulls)
    check("baselines", t_baselines)
    check("classical", t_classical)
    check("cmsbm", t_cmsbm)
    check("rewire", t_rewire)
    check("floor", t_floor)
    check("data", t_data)
    check("gabm", t_gabm)
    n_fail = sum(1 for v in results.values() if not v.startswith("PASS"))
    print("\n=== SMOKE SUMMARY ===")
    for k, v in results.items():
        print(f"  {k:10s} {v}")
    if n_fail == 0:
        print("SMOKE OK")
        return 0
    print(f"SMOKE FAIL ({n_fail} module(s))")
    return 1


if __name__ == "__main__":
    sys.exit(main())
