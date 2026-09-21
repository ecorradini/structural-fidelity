# `sfp` library notes — Paper A (Structural-Fidelity Profile)

Importable package at `experiments/src/sfp/` (`import sfp` after adding
`experiments/src` to `sys.path`). Fixed random seed convention: **42**. No module
fabricates results; every number must come from executed code. LLM calls are
cached and budget-capped.

Smoke status (all green): `python -m sfp.smoke` from `experiments/src`.
Run flags: `SFP_SMOKE_NO_LLM=1` skips the 2 live LLM calls; `SFP_SMOKE_NO_NET=1`
skips dataset downloads (Aarhus still loads from the local copy).

---

## `metrics.py` — the five SFP components (README §5–8)

Single-layer functionals (take an `nx.Graph`):
- `degree_assortativity(G)` → `r_deg` (S1)
- `attribute_assortativity(G, attr)` → `r_a` (S1)
- `friendship_paradox_beta(G)` → `beta` (S4); isolated nodes excluded
- `algebraic_connectivity(G, seed=42)` → `lambda_2` of the giant component (S5)
- `molloy_reed_pc(G)` → `p_c = <k>/(<k^2>-<k>)` (S5); `inf` when denominator ≤ 0
- `single_layer_functionals(G, attr=None, seed=42)` → dict of all five

Multiplex functionals (take `layers={name: nx.Graph}`, `nodes` over a shared set):
- `interlayer_degree_correlation(layers, nodes)` → per-pair `{pearson, spearman}` (ρ)
- `cross_layer_assortativity(layers, nodes)` → per-pair `r^x`
- `edge_overlap_jaccard(layers)` → per-pair Jaccard `o`
- `multiplex_profile_vector(layers, nodes)` → `(Π vector, labels)`
- `S2_aggregate(layers_sim, layers_real, nodes_sim, nodes_real, null_sd=None)` →
  Frobenius gap of Π (standardized by `null_sd` if given) — the aggregate S2

Community (S3):
- `detect_communities(G, method="greedy"|"lpa", seed=42)` → list of node-sets
  (`greedy_modularity_communities` / `asyn_lpa_communities`)
- `community_overlap_S3(G, reference_cover, nodes, method, seed)` →
  `{nmi, omega, S3}`, `S3 = ½[(1−NMI)+(1−Ω)]` (alignment-dependent; seeded probe).
  NMI via `sklearn.normalized_mutual_info_score`; Ω is pair-agreement overlap.

Calibration / thresholds (README Definition 1/3):
- `standardized_divergence(phi_sim, phi_real, null_sd)` → `D_phi = |Δφ|/null_sd`
- `empirical_quantile_threshold(null_values, phi_real, null_sd, q=95)` → `t_phi`,
  the per-component empirical 95th-pct FAIL threshold
- `component_pass_fail(D_phi, t_phi)` → PASS = `D_phi < t_phi`

## `nulls.py` — null-model samplers + ensembles (README §5/§7)

- `config_model_sample(G, seed)` — configuration model (degree sequence; collapses
  parallel/self edges → simple graph, so degree sum can drop slightly)
- `double_edge_swap_sample(G, seed, n_swaps_factor=10, preserve_assortativity=False)`
  — **exact** degree-preserving swaps; `preserve_assortativity=True` accepts only
  swaps holding `r_deg` within tol ⇒ dk-2.1-style null
- `layer_shuffle_sample(layers, nodes, seed, shuffle_layers=None)` — multiplex
  layer-shuffle (preserves each layer marginally, destroys inter-layer alignment)
- `ensemble_single(G, attr=None, n_samples=100, base_seed=42, sampler="config"|"dk21"|"swap")`
  → dict of lists for `r_deg, r_a, beta, lambda2, pc`
- `ensemble_multiplex(layers, nodes, n_samples, base_seed, functional=None)` → list
- `summarize(values)` → `{mean, sd, n_finite, q:{5,25,50,75,95}}`

## `baselines.py` — competitor metrics (README §8)

- `rbf_mmd2(x, y, gamma=None)` → `(mmd2, gamma)`; Gaussian RBF, median heuristic
- `degree_mmd(G_sim, G_real)` → `{mmd2, gamma, ks_stat, ks_pvalue}`
- `idgg_fidelity_score(G_sim, G_real, weights=None)` → IDGG-style score = RBF-MMD on
  degree + clustering + Laplacian spectrum + edge-overlap term (lower = more faithful)
- `control_mmd(G_sim, G_real, seed=42)` → MMD on a random structurally-irrelevant
  node feature (the deliberately-useless H3c control)

## `classical.py` — best non-LLM generator reference (README §8 anchor)

- `fit_dcsbm(G, n_blocks=None, method="greedy", seed=42)` → degree-corrected SBM model
- `sample_dcsbm(model, seed=None)` → sampled graph (degree-corrected block affinities)
- `fit_correlated_multiplex(layers, nodes, seed=42)` → `{n, B, tau, rho_obs}` (CMSBM
  params estimated from a real 2-layer target; τ from ρ)
- `sample_correlated_multiplex(model, seed=None)` → `(layers, nodes, latent)`

## `cmsbm.py` — Correlated-Multiplex SBM (README Prop. 4)

- `sample_cmsbm(n, B, tau, seed=42, attr_name="block")` → `(layers, nodes, latent)`;
  2 layers, 2 blocks, inter-layer block correlation τ∈[−1,1]
- `expected_degree(n, B)` — per-node expected degree, **independent of τ**
- `constant_degree_tau_pair(n, base_p, contrast, tau_lo, tau_hi)` → `{B, tau_lo,
  tau_hi, expected_degree}` with a row-balanced B so the degree law is identical
  across τ (the Le Cam two-point witness)
- `estimate_tau_from_blocks(latent)` → `2·P(z1=z2)−1` (known labels)
- `estimate_tau_from_rho(layers, nodes, B=None, ...)` → `{tau_hat, rho_obs, curve}`
  (monotone ρ→τ calibration, inverted onto the observed ρ)

## `rewire.py` — Xulvi-Brunet-Sokolov rewiring (README Obs. 2)

- `xbs_rewire(G, target="assortative"|"disassortative", n_steps=None, seed=42, p=1.0)`
  → new graph with the **identical degree sequence**, assortativity pushed toward target
- `assortativity_ladder(G, levels=5, seed=42)` → `[(label, graph, r_deg)]`
  (disassortative / original / assortative), degree sequence preserved throughout

## `gabm.py` — LLM GABM runner (README §6/§10)

- `LLMClient(model=DEFAULT_MODEL, max_calls=1000, cache_path=..., env_path=...)`
  — reads `OPENAI_KEY` from repo `.env` (passed explicitly, never printed);
  sha256 prompt cache → `results/llm_cache.jsonl`; retry+backoff; hard call budget;
  `.verify_model()`, `.complete(prompt)`, `.est_cost_usd()`
- `make_personas(n, persona_richness="none"|"demographic"|"rich", seed=42)`
- `persona_summary(p, persona_richness)`, `parse_ids(text, valid_ids)`
- `run_gabm(client, n=40, rounds=4, cand_k=6, seed=42, persona_richness="demographic",
  recommender=False, layers=("friendship","professional"))`
  → `(layer_graphs, personas, meta)`. Calls = `n·rounds·len(layers)`. On budget abort
  returns partial graphs with `meta['completed']=False`. `recommender=True` biases
  candidate exposure toward high-degree nodes (exposure homogenization).
- Smoke uses exactly 2 live calls; default model `gpt-4o-mini` (verified working).

## `floor.py` — real-vs-real measurement floor (README §8 upper anchor)

- `random_node_split(nodes, seed=42)` / `temporal_edge_split(G, time_attr="time")`
- `real_vs_real_single(G, attr=None, split="node"|"temporal", seed=42, n_null=100,
  null_sampler="config")` → per-functional `{phiA, phiB, null_sd, D_phi}`
- `real_vs_real_multiplex(layers, nodes, seed=42, n_null=100)` →
  `{S2_raw, null_sd, S2_standardized}`

## `data.py` — public multiplex datasets

Loaders (download + cache under `experiments/data/<key>_raw/` on first call):
- `load_aarhus()` → `(layers[5], nodes[61])` — already present locally
- `load_lazega()` → `(layers[3], nodes[71], attrs)` — node attributes attached
  (status, gender, office, seniority, age, practice, law_school)
- `load_euair()` → `(layers[37], nodes≈450)`
- `load_fao(top_layers=10)` → `(layers, nodes≈214)`; keeps the densest layers
  (`top_layers=None` for all 364)
- `load_karate()` → single-layer sanity target (attr `club`)
- `list_datasets()` → source/citation registry

### Dataset sources (CoMuNe Lab — Manlio De Domenico, https://manliodedomenico.com/data/)

| key | dataset | layers | nodes | citation |
|---|---|---|---|---|
| aarhus | CS-Aarhus social multiplex | 5 | 61 | Magnani, Micenkova & Rossi (2013) |
| lazega | Lazega Law Firm | 3 | 71 | Lazega (2001); Snijders et al. |
| euair | EU Air Transportation | 37 | 450 | Cardillo et al. (2013) Sci. Rep. |
| fao | FAO Trade | 364 | 214 | De Domenico et al. (2015) Nat. Commun. |

Common edge format: `layerID nodeID nodeID weight` (undirected; self-loops dropped).
Fallback mirrors (Netzschleuder) recorded in `data.FALLBACK_URLS`; CoMuNe is primary.

---

## Conventions

- Seed 42 everywhere; pass `seed=` through to all stochastic functions.
- Matplotlib (when used downstream) must use the Agg backend; figures as vector PDF.
- Save raw outputs to `results/` as JSON/CSV. Do not invent numbers.
- LLM key handling: read from `<repo>/.env` (`OPENAI_KEY=...`), strip quotes/space,
  pass `api_key=` explicitly; never hardcode/print/write the key.
