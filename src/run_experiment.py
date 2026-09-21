"""Main SFP experiment runner.

Pipeline:
  1. Load real targets: CS-Aarhus multiplex (5 layers), Zachary karate (attributed).
  2. Run minimal LLM GABM -> 2-layer simulated multiplex (friendship, professional).
  3. Compute SFP components (real, sim, config-model null) for both targets.
  4. Compute degree-only baseline (RBF-MMD + KS) for both targets.
  5. Compute multiplex inter-layer correlation + edge overlap for Aarhus and GABM.
  6. Write results/sfp_results.json, results/degree_baseline.json, run log.

Seed 42 throughout. LLM hard cap 1000 calls.
"""
import os
import sys
import json
import random
import datetime
import numpy as np
import networkx as nx

import sfp_metrics as M
import datasets as D
import llm_gabm as G

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 42
N_NULL = 200
MAX_CALLS = 1000

LOG = []
def log(msg):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line)
    LOG.append(line)


def single_layer_profile(G_real, G_sim, attr_real, attr_sim, name, n_null=N_NULL):
    """Compute the 5-component SFP for one single-layer target.

    attr_real/attr_sim: the node attribute used for attribute assortativity.
    """
    log(f"--- {name}: SFP single-layer (attr_real={attr_real}, attr_sim={attr_sim}) ---")
    # real functionals
    phi_real = {
        "r_deg": M.degree_assortativity(G_real),
        "r_a": M.attribute_assortativity(G_real, attr_real),
        "beta": M.friendship_paradox_beta(G_real),
        "lambda2": M.algebraic_connectivity(G_real),
        "pc": M.molloy_reed_pc(G_real),
    }
    phi_sim = {
        "r_deg": M.degree_assortativity(G_sim),
        "r_a": M.attribute_assortativity(G_sim, attr_sim),
        "beta": M.friendship_paradox_beta(G_sim),
        "lambda2": M.algebraic_connectivity(G_sim),
        "pc": M.molloy_reed_pc(G_sim),
    }
    log(f"{name} phi_real={ {k: round(v,4) if np.isfinite(v) else v for k,v in phi_real.items()} }")
    log(f"{name} phi_sim ={ {k: round(v,4) if np.isfinite(v) else v for k,v in phi_sim.items()} }")
    # null ensemble on REAL target
    null = M.null_ensemble_single(G_real, attr_real, n_samples=n_null, base_seed=SEED)
    out = {}
    for comp in ["r_deg", "r_a", "beta", "lambda2", "pc"]:
        summ = M.summarize_null(null[comp])
        D_phi = M.standardized_divergence(phi_sim[comp], phi_real[comp], summ["sd"])
        thr95 = M.threshold_95(null[comp], phi_real[comp], summ["sd"])
        out[comp] = {
            "phi_real": phi_real[comp], "phi_sim": phi_sim[comp],
            "null_mean": summ["mean"], "null_sd": summ["sd"],
            "null_n_finite": summ["n_finite"],
            "D_phi": D_phi, "threshold_95": thr95,
            "fail_vs_thr95": bool(np.isfinite(D_phi) and np.isfinite(thr95) and D_phi > thr95),
            "fail_vs_2": bool(np.isfinite(D_phi) and D_phi > 2.0),
        }
    return out


def multiplex_block(layers, nodes, label):
    log(f"--- multiplex functionals: {label} ---")
    rho = M.interlayer_degree_correlation(layers, nodes)
    overlap = M.edge_overlap_jaccard(layers)
    log(f"{label} interlayer degree corr = {rho}")
    log(f"{label} edge overlap (Jaccard) = {overlap}")
    return {"interlayer_degree_corr": rho, "edge_overlap_jaccard": overlap,
            "layer_node_counts": {k: layers[k].number_of_nodes() for k in layers},
            "layer_edge_counts": {k: layers[k].number_of_edges() for k in layers}}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    log(f"SEED={SEED}, N_NULL={N_NULL}, MAX_CALLS={MAX_CALLS}")

    # ---- 1. real targets ----
    aarhus_layers, aarhus_nodes = D.load_aarhus()
    log(f"CS-Aarhus loaded: {len(aarhus_nodes)} nodes, layers="
        f"{ {k: aarhus_layers[k].number_of_edges() for k in aarhus_layers} }")
    karate = D.load_karate()
    log(f"Karate loaded: {karate.number_of_nodes()} nodes, {karate.number_of_edges()} edges")

    # ---- 2. LLM GABM ----
    log("Running LLM GABM...")
    client = G.LLMClient(max_calls=MAX_CALLS)
    sim_layers, personas, gabm_meta = G.run_gabm(
        client, n=40, rounds=4, cand_k=6, seed=SEED,
        layers=("friendship", "professional"))
    gabm_meta["api_calls"] = client.calls
    gabm_meta["cache_hits"] = client.cache_hits
    gabm_meta["in_tokens"] = client.in_tokens
    gabm_meta["out_tokens"] = client.out_tokens
    gabm_meta["est_cost_usd"] = client.est_cost_usd()
    log(f"GABM done: completed={gabm_meta['completed']} rounds={gabm_meta['rounds_completed']} "
        f"api_calls={client.calls} cache_hits={client.cache_hits} "
        f"est_cost=${client.est_cost_usd():.4f}")
    for ly in sim_layers:
        log(f"  sim layer '{ly}': {sim_layers[ly].number_of_edges()} edges")
    sim_nodes = sorted(sim_layers["friendship"].nodes())

    # ---- 3. SFP single-layer profiles ----
    # Karate: real attributed single-layer target. attr='club'.
    # Sim single-layer target = GABM friendship layer. attr='leaning'.
    karate_profile = single_layer_profile(
        karate, sim_layers["friendship"], "club", "leaning", "karate")

    # Aarhus: use a representative single-layer (facebook = primary social layer)
    # as the single-layer real target for the 5-component profile too.
    aarhus_fb = aarhus_layers["facebook"]
    # Aarhus has no node attribute -> attribute assortativity not defined for it;
    # we record r_a as undefined for aarhus single-layer profile (no attr).
    aarhus_profile = single_layer_profile_no_attr(
        aarhus_fb, sim_layers["friendship"], "aarhus_facebook")

    # ---- 4. degree baseline ----
    log("--- degree-only baseline (RBF-MMD + KS) ---")
    base_karate = M.degree_baseline(sim_layers["friendship"], karate)
    base_aarhus = M.degree_baseline(sim_layers["friendship"], aarhus_fb)
    # PASS = small MMD + non-significant KS (alpha=0.05)
    base_karate["pass"] = bool(base_karate["ks_pvalue"] > 0.05)
    base_aarhus["pass"] = bool(base_aarhus["ks_pvalue"] > 0.05)
    log(f"karate baseline: {base_karate}")
    log(f"aarhus_facebook baseline: {base_aarhus}")

    # ---- 5. multiplex blocks ----
    aarhus_mx = multiplex_block(aarhus_layers, aarhus_nodes, "CS-Aarhus")
    gabm_mx = multiplex_block(sim_layers, sim_nodes, "GABM")
    # role mapping log (SPEC 3.6): friendship->Aarhus social layers; professional->Work/Coauthor
    role_mapping = {
        "friendship": ["facebook", "leisure", "lunch"],
        "professional": ["work", "coauthor"],
    }

    # ---- 6. write outputs ----
    sfp_results = {
        "seed": SEED, "n_null_samples": N_NULL,
        "datasets": {
            "aarhus": {"source": "CoMuNe Lab (manliodedomenico.com/data) CS-Aarhus_Multiplex_Social.zip",
                       "nodes": len(aarhus_nodes), "layers": list(aarhus_layers.keys())},
            "karate": {"source": "networkx.karate_club_graph()", "nodes": karate.number_of_nodes(),
                       "attr": "club"},
        },
        "gabm_meta": {k: v for k, v in gabm_meta.items() if k != "prompt_templates"},
        "single_layer_profiles": {
            "karate_vs_gabm_friendship": karate_profile,
            "aarhus_facebook_vs_gabm_friendship": aarhus_profile,
        },
        "multiplex": {
            "aarhus": aarhus_mx,
            "gabm": gabm_mx,
            "role_mapping": role_mapping,
        },
    }
    with open(os.path.join(RESULTS, "sfp_results.json"), "w") as f:
        json.dump(sfp_results, f, indent=2)
    log("wrote results/sfp_results.json")

    degree_baseline = {
        "seed": SEED,
        "karate_vs_gabm_friendship": base_karate,
        "aarhus_facebook_vs_gabm_friendship": base_aarhus,
        "interpretation": "PASS = non-significant KS (p>0.05). MMD/gamma reported.",
    }
    with open(os.path.join(RESULTS, "degree_baseline.json"), "w") as f:
        json.dump(degree_baseline, f, indent=2)
    log("wrote results/degree_baseline.json")

    # prompt templates + full meta to a sidecar for the log
    with open(os.path.join(RESULTS, "gabm_full_meta.json"), "w") as f:
        json.dump(gabm_meta, f, indent=2)

    with open(os.path.join(RESULTS, "run_log.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    log("wrote results/run_log.txt")
    return 0


def single_layer_profile_no_attr(G_real, G_sim, name, n_null=N_NULL):
    """SFP profile for a real target without a node attribute (r_a omitted)."""
    log(f"--- {name}: SFP single-layer (no attribute -> r_a undefined) ---")
    phi_real = {
        "r_deg": M.degree_assortativity(G_real),
        "beta": M.friendship_paradox_beta(G_real),
        "lambda2": M.algebraic_connectivity(G_real),
        "pc": M.molloy_reed_pc(G_real),
    }
    phi_sim = {
        "r_deg": M.degree_assortativity(G_sim),
        "beta": M.friendship_paradox_beta(G_sim),
        "lambda2": M.algebraic_connectivity(G_sim),
        "pc": M.molloy_reed_pc(G_sim),
    }
    log(f"{name} phi_real={ {k: round(v,4) if np.isfinite(v) else v for k,v in phi_real.items()} }")
    log(f"{name} phi_sim ={ {k: round(v,4) if np.isfinite(v) else v for k,v in phi_sim.items()} }")
    # null without attribute
    rng = np.random.RandomState(SEED)
    rows = {"r_deg": [], "beta": [], "lambda2": [], "pc": []}
    for s in range(n_null):
        CM = M.config_model_sample(G_real, SEED + 1 + s)
        rows["r_deg"].append(M.degree_assortativity(CM))
        rows["beta"].append(M.friendship_paradox_beta(CM))
        rows["lambda2"].append(M.algebraic_connectivity(CM))
        rows["pc"].append(M.molloy_reed_pc(CM))
    out = {}
    for comp in ["r_deg", "beta", "lambda2", "pc"]:
        summ = M.summarize_null(rows[comp])
        D_phi = M.standardized_divergence(phi_sim[comp], phi_real[comp], summ["sd"])
        thr95 = M.threshold_95(rows[comp], phi_real[comp], summ["sd"])
        out[comp] = {
            "phi_real": phi_real[comp], "phi_sim": phi_sim[comp],
            "null_mean": summ["mean"], "null_sd": summ["sd"], "null_n_finite": summ["n_finite"],
            "D_phi": D_phi, "threshold_95": thr95,
            "fail_vs_thr95": bool(np.isfinite(D_phi) and np.isfinite(thr95) and D_phi > thr95),
            "fail_vs_2": bool(np.isfinite(D_phi) and D_phi > 2.0),
        }
    out["r_a"] = {"note": "undefined: CS-Aarhus has no node attribute"}
    return out


if __name__ == "__main__":
    sys.exit(main())
