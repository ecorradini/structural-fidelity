# EXPERIMENT LOG — Structural-Fidelity Profile (Paper A)

Run date: 2026-06-26. Seed: **42** everywhere. Model: **gpt-4o-mini**,
temperature **0.7**. All numbers below are quoted from the saved files in
`results/`; nothing is hand-computed.

---

## 1. Datasets actually used

### CS-Aarhus multiplex (primary multiplex target) — SUCCESS, no fallback needed
- **Source that succeeded:** CoMuNe Lab,
  `https://manliodedomenico.com/data/CS-Aarhus_Multiplex_Social.zip`
  (HTTP 200, 41,545-byte zip). Extracted to
  `data/aarhus_raw/CS-Aarhus_Multiplex_Social/Dataset/`.
- **Sources tried first and failed (logged):**
  1. `https://networks.skewed.de/net/cs_aarhus/files/cs_aarhus.csv.zip` → HTTP 404.
  2. `https://networks.skewed.de/net/cs_aarhus/files/cs_aarhus.graphml.zip` → HTTP 404.
- **Parsed contents:** 61 nodes, 5 layers. Edge file format
  `layerID nodeID nodeID weight`. Layer labels from `CS-Aarhus_layers.txt`:
  `lunch, facebook, coauthor, leisure, work`. Per-layer edge counts (simple,
  self-loops removed): lunch 193, facebook 124, coauthor 21, leisure 88,
  work 194.
- **No fallback (Lazega / 2-layer Netzschleuder) was needed** — the primary
  source downloaded on the first CoMuNe attempt.

### Zachary karate club (small attributed single-layer target) — SUCCESS
- `networkx.karate_club_graph()`; 34 nodes, 78 edges. Node attribute
  **`club`** ∈ {Mr. Hi, Officer} used for attribute assortativity. No download.

---

## 2. System under test — minimal LLM GABM

- **N = 40** agents, **R = 4** rounds, **2 layers** (`friendship`,
  `professional`), candidate sample size **k = 6** per agent per round.
- Each agent persona has 2 attributes: `interest_topic` ∈ {sports, politics,
  tech, art, science} and `leaning` ∈ {A, B}, sampled from a uniform fixed
  distribution (seeded `random.Random(42)`).
- Per round, per layer, per agent: show k candidate persona summaries (not the
  graph), ask gpt-4o-mini for a JSON list of ids to befriend (1–3). Chosen ties
  added as **undirected** edges to that layer.
- **Prompt templates** (verbatim) are stored in
  `results/gabm_full_meta.json` → `prompt_templates`. The `friendship` prompt
  asks for people *similar* to the agent; the `professional` prompt asks for
  *complementary/diverse* collaborators (this is what produces the divergent
  inter-layer structure).
- Resulting simulated layers: **friendship 203 edges, professional 328 edges**
  on the 40-agent shared node set.

### LLM call budget and cost
- **Hard cap:** 1000 calls (`MAX_CALLS`), global counter, aborts gracefully and
  still writes partial graphs on `BudgetError`.
- **Smoke test first:** 2 real calls — both succeeded
  (`[friendship] [3, 5]`, `[professional] [4]`).
- **Full GABM run:** **320 API calls** (= 40 agents × 4 rounds × 2 layers),
  0 cache hits on the fresh run, `completed=True`, all 4 rounds finished.
- **Total real API calls this session: 322** (2 smoke + 320 GABM), **well under
  the 1000 cap.**
- **Tokens:** 45,760 prompt + 2,218 completion (GABM).
  **Approximate cost ≈ $0.0082 USD** (gpt-4o-mini @ $0.00015/1k in,
  $0.0006/1k out), quoted from `sfp_results.json:gabm_meta.est_cost_usd`.
  Including the 2 smoke calls the total is well under $0.01.
- **Cache:** every raw response written to `results/llm_cache.jsonl` keyed by
  `sha256(prompt)` (322 lines). Reruns reuse the cache and spend $0.
- Retry: 5 attempts, exponential backoff (1,2,4,8,16 s). API key parsed from
  the root `.env` (`OPENAI_KEY=`), passed explicitly to `OpenAI(api_key=...)`,
  never printed or written to any output.

---

## 3. Metrics, null model, baseline

- **SFP components** (SPEC §3): degree assortativity `r_deg`, attribute
  assortativity `r_a`, friendship-paradox magnitude `beta`, algebraic
  connectivity `lambda2` (Fiedler value of the giant component), Molloy–Reed
  `pc = mean_k/(mean_ksq−mean_k)`.
- **Null:** configuration model preserving the exact degree sequence
  (`nx.configuration_model`, collapsed to a simple graph), **200 samples** per
  real target, seeds `42+1 … 42+200`. Attribute-null permutes the attribute
  labels onto each null sample. `nullSD` is the ddof=1 SD over finite samples.
- **Standardized divergence** `D_phi = |phi(sim) − phi(real)| / nullSD(real)`.
  FAIL threshold = empirical 95th percentile of
  `|phi(null) − phi(real)| / nullSD` per component; `D=2` also reported as a
  reference.
- **Multiplex (SPEC §3.6):** inter-layer degree correlation (Pearson +
  Spearman) and edge-overlap Jaccard for every layer pair (Aarhus: 10 pairs;
  GABM: 1 pair). Role mapping logged: friendship→{facebook, leisure, lunch},
  professional→{work, coauthor}.
- **Degree-only baseline (SPEC §5):** RBF-kernel MMD² (gamma by median
  heuristic) + two-sample KS on the degree sequences. PASS = non-significant
  KS (p > 0.05).

---

## 4. Key measured numbers (quoted from `results/`)

### SFP single-layer profiles (GABM friendship layer vs. real targets)

**karate vs GABM-friendship** (`sfp_results.json` →
`single_layer_profiles.karate_vs_gabm_friendship`):

| comp | phi_real | phi_sim | nullSD | D_phi | thr95 | FAIL>thr95 | FAIL>2 |
|---|---|---|---|---|---|---|---|
| r_deg   | −0.4756 | 0.0525 | 0.0849 | 6.223  | 5.539 | yes | yes |
| r_a     | 0.7175  | 1.0000 | 0.1143 | 2.471  | 8.217 | no  | yes |
| beta    | 1.0945  | 0.0696 | 0.1051 | 9.751  | 6.566 | yes | yes |
| lambda2 | 1.1871  | 5.3231 | 0.1503 | 27.510 | 6.212 | yes | yes |
| pc      | 0.1477  | 0.1011 | 0.0176 | 2.651  | 5.285 | no  | yes |

**aarhus_facebook vs GABM-friendship**
(`single_layer_profiles.aarhus_facebook_vs_gabm_friendship`; `r_a` undefined —
CS-Aarhus has no node attribute):

| comp | phi_real | phi_sim | nullSD | D_phi | thr95 | FAIL>thr95 | FAIL>2 |
|---|---|---|---|---|---|---|---|
| r_deg   | 0.0027 | 0.0525 | 0.0853 | 0.584  | 2.611 | no  | no  |
| beta    | 0.2168 | 0.0696 | 0.0281 | 5.237  | 2.102 | yes | yes |
| lambda2 | 1.3806 | 5.3231 | 0.2342 | 16.835 | 2.306 | yes | yes |
| pc      | 0.1175 | 0.1011 | 0.0065 | 2.538  | 6.536 | no  | yes |

### Degree-only baseline (`degree_baseline.json`)
- karate vs GABM-friendship: **MMD² = 0.6169**, gamma = 5.0,
  KS D = 0.7441, **KS p = 1.68e-10 → baseline FAIL** (degrees differ).
- aarhus_facebook vs GABM-friendship: **MMD² = 0.4538**, gamma = 6.0,
  KS D = 0.6057, **KS p = 6.75e-09 → baseline FAIL**.

### Multiplex inter-layer degree correlation (`sfp_results.json` → `multiplex`)
- **CS-Aarhus: every layer pair is POSITIVE** (Pearson 0.016 … 0.430; e.g.
  facebook|work = **+0.4295**, lunch|leisure = +0.341).
- **GABM friendship|professional: Pearson = −0.3816, Spearman = −0.3485
  (NEGATIVE).**
- Edge-overlap Jaccard — Aarhus pairs 0.058 … 0.339; GABM
  friendship|professional = 0.154.

---

## 5. Headline analysis (measured, not presupposed)

The SPEC asks whether the degree-only baseline would PASS while
assortativity/inter-layer/spectral divergences FAIL. **The measured outcome is
partially different from that presupposition and is reported honestly:**

1. **The degree-only baseline does NOT pass here.** The GABM produces a denser
   friendship layer (mean degree ≈ 10) than either real target (karate ≈ 4.6,
   Aarhus-facebook ≈ 4), so the KS test rejects equality of degree
   distributions (p ≈ 1e-10 and 7e-9). So on *these* targets the degree
   baseline already flags a problem — it does not give a false PASS.
2. **Where the SFP adds clear diagnostic value is the MULTIPLEX and SPECTRAL
   components**, which encode failures the degree distribution cannot express
   even in principle:
   - **Inter-layer correlation SIGN FLIP:** the real CS-Aarhus multiplex has
     *positive* inter-layer degree correlation on all 10 layer pairs (a
     hub-aligns-across-layers structure), while the GABM's two layers are
     *anti-correlated* (−0.38). A degree-distribution metric is invariant to
     this by construction — it cannot see the joint cross-layer structure.
   - **Spectral divergence is the largest single signal:** `lambda2` diverges
     by **D = 27.5** (karate) and **D = 16.8** (Aarhus-fb), far beyond the
     null 95th-percentile thresholds (6.2 and 2.3). The GABM's friendship layer
     is far more globally connected (λ₂ = 5.32) than the sparse, modular real
     networks (1.19, 1.38).
   - **Friendship-paradox sign/magnitude failure:** real targets have strong
     positive β (karate 1.09, Aarhus-fb 0.22) whereas the GABM has β ≈ 0.07
     (D = 9.8 and 5.2) — the LLM-built graph lacks the degree heterogeneity
     that drives the paradox.
3. **Diagnostic verdict (one line):** on these targets the degree baseline is
   *also* a FAIL, but the SFP localizes *which* structure is wrong — multiplex
   inter-layer correlation reverses sign and spectral connectivity is the
   dominant divergence — information a degree-only MMD/KS score cannot provide.
   This supports the paper's claim that the profile is *diagnostic*, while
   correcting the strawman that a degree metric would necessarily PASS: the
   honest result is that the SFP's added value is *resolution and localization*
   of the failure (multiplex + spectral), not merely catching a failure the
   baseline misses.

---

## 6. Output files

- `results/sfp_results.json` — every raw and standardized value for both
  single-layer profiles (`phi_real, phi_sim, null_mean, null_sd, D_phi,
  threshold_95, fail_vs_thr95, fail_vs_2`), the multiplex inter-layer
  correlation + edge-overlap blocks for Aarhus and GABM, the role mapping,
  seeds, null-sample count, and GABM meta (call count, cost, tokens).
- `results/degree_baseline.json` — MMD², gamma, KS D, KS p-value, PASS/FAIL
  per target.
- `results/gabm_full_meta.json` — full GABM meta incl. verbatim prompt
  templates.
- `results/llm_cache.jsonl` — 322 cached raw LLM responses keyed by prompt hash.
- `results/run_log.txt` — timestamped run log.
- `figures/sfp_profile.pdf` — per-component standardized-divergence bar chart
  (two panels, log scale) with per-component null-95th-percentile threshold
  dashes and a D=2 reference line; red=FAIL, blue=PASS.
- `figures/degree_vs_structure.pdf` — degree-distance (KS D-stat) vs. max
  structural SFP divergence per target.

---

## 7. Deviations from SPEC.md

- **Key env var name:** SPEC §0 says read `OPENAI_API_KEY`; the task harness
  specifies the key lives in the root `.env` as `OPENAI_KEY=`. We followed the
  harness: parsed `OPENAI_KEY` from `/…/sna-llm/.env`, passed explicitly to the
  OpenAI client. No key printed or written.
- **Aarhus single-layer profile uses the `facebook` layer** as the
  representative single-layer real target for the 5-component profile (Aarhus is
  natively multiplex; SPEC's 5-component profile is single-layer). Attribute
  assortativity `r_a` is recorded as *undefined* for the Aarhus single-layer
  profile because CS-Aarhus ships no node attribute — this is documented inline
  in the JSON. The attributed single-layer profile uses **karate** (`club`) as
  intended. Multiplex inter-layer metrics use all 5 Aarhus layers.
- **GABM degree distribution is denser than the real targets**, so the degree
  baseline FAILs rather than PASSes. This is reported as the *measured* result
  (Section 5), not engineered away — per the integrity requirement to report
  what is measured and not presuppose the outcome.
- All other SPEC items (seed 42, ≥200 null samples, exact formulas, multiplex
  Pearson+Spearman, edge overlap, RBF-MMD + KS baseline, required output
  filenames) were followed.
