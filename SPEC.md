# SPEC — Structural-Fidelity Profile (minimum-viable, REAL run)

Implementation-ready specification for the single headline experiment of
Paper A. The experiments agent MUST follow this file exactly. It is
self-contained; the paper's `paper/main.tex` Section "Methodology and
Experimental Design" is the prose counterpart.

Goal: compute a **Structural-Fidelity Profile** for a minimal LLM GABM
against two real targets, standardized by a configuration-model null, and
show — with the actual measured numbers — whether a degree-only baseline
would PASS while higher-order / multiplex / spectral divergences FAIL. Do
NOT presuppose the outcome; report what is measured.

---

## 0. Environment

- Python 3.10+. Packages: `networkx`, `numpy`, `scipy`, `matplotlib`,
  `openai` (or compatible client), `requests`.
- LLM: `gpt-4o-mini` via the OpenAI API. Read the key from env
  `OPENAI_API_KEY`. Fixed temperature (log the value used; default 0.7).
- **Hard cap: at most 1000 LLM calls total.** Maintain a global counter;
  abort with a logged error if the budget would be exceeded.
- Seed everything: `numpy`, `random`, GABM persona assignment, candidate
  sampling, and the null draws. Log all seeds.

---

## 1. Real targets (datasets)

### 1.1 CS-Aarhus multiplex (primary multiplex target)
- 61 nodes, 5 layers: Facebook, Leisure, Work, Coauthor, Lunch
  (De Domenico et al.; Magnani et al. 2013).
- Download — try in order, log which succeeded:
  1. CoMuNe Lab: https://manliodedomenico.com/data  (look for
     "CS-Aarhus" / "CS_Aarhus_Multiplex_Social"; a zip of edge lists with a
     `*.edges` file of `layerID nodeID nodeID weight`).
  2. Netzschleuder: https://networks.skewed.de  dataset key
     **`cs_aarhus`**. Programmatic: the `graph-tool` collection, or the
     direct CSV/GraphML export from the dataset page.
- **Fallback (only after >=2 failed source attempts), and DOCUMENT it in
  `EXPERIMENT_LOG.md`:**
  - (a) Lazega law-firm multiplex (71 nodes, 3 layers: advice, friendship,
    co-work), OR
  - (b) build a 2-layer target from two real Netzschleuder graphs on a
    shared node set.
  - Record which fallback, the URLs tried, and why.

### 1.2 Zachary karate club (small attributed single-layer target)
- `G = networkx.karate_club_graph()` (34 nodes). Node attribute `club`
  (values `'Mr. Hi'` / `'Officer'`) is the categorical attribute for
  attribute assortativity. No download needed.

Store parsed edge lists under `data/` (multiplex as
per-layer edge lists on a shared node index).

---

## 2. System under test — minimal LLM GABM

- `N ≈ 40` agents. Each agent has a short persona with 1–2 structured
  attributes, e.g. `interest_topic` (small fixed vocabulary, ~5 values)
  and `leaning` (e.g. `{left, center, right}` or `{A, B}`). Sample
  attributes from a fixed, logged distribution.
- `R ≈ 4` rounds. In each round, for each agent:
  - draw a small random sample of candidate alters (e.g. 5–8) and present
    ONLY their persona summaries (not the current graph);
  - prompt `gpt-4o-mini` to return which candidate(s) the agent would
    befriend (structured/parseable output, e.g. a JSON list of ids);
  - add the chosen ties as **undirected** edges to the simulated graph.
- **Multiplex variant (for the Aarhus comparison):** elicit two layers,
  `friendship` and `professional`, from the same agents/personas (two
  prompts, or one prompt returning two labelled choice sets). Produces a
  2-layer simulated multiplex on the shared agent set.
- **Call budget arithmetic:** 1 call / agent / round / layer ≈
  40 × 4 × 2 = 320 calls ≤ 1000. Count retries/batches against the cap.
- Log: prompt template(s), temperature, seed, candidate-sample size, raw
  responses (or a hash + sample), and the final call count.

Output: `Gtheta` (single-layer friendship graph) and, for multiplex,
`{friendship, professional}` layers on the shared agent set.

---

## 3. Metrics — exact formulas

Compute every scalar on (a) real target `Gstar`, (b) simulated `Gtheta`,
and (c) each null sample (Section 4). Use NetworkX where named.

1. **Degree assortativity** `r_deg`:
   `nx.degree_assortativity_coefficient(G)`.
2. **Attribute assortativity** `r_a`:
   `nx.attribute_assortativity_coefficient(G, attr)`.
   - karate: `attr='club'`; GABM: `attr='leaning'`.
3. **Friendship-paradox magnitude** `beta`:
   ```
   beta = mean_i( meandeg(neighbors_i) - deg_i ) / mean_i( deg_i )
   ```
   where `meandeg(neighbors_i) = mean_{j in N(i)} deg_j`; exclude isolated
   nodes from the inner mean.
4. **Algebraic connectivity** `lambda_2` (Fiedler value): second-smallest
   eigenvalue of the combinatorial Laplacian `L = D - A` of the **giant
   connected component**. `nx.algebraic_connectivity(GCC)`.
5. **Molloy–Reed percolation threshold** `p_c`:
   ```
   p_c = mean_k / (mean_ksq - mean_k)
   mean_k   = mean_i deg_i
   mean_ksq = mean_i deg_i^2
   ```
   (Guard the denominator; if <= 0, record as undefined/inf and note it.)
6. **Multiplex (Aarhus + 2-layer GABM only):**
   - inter-layer degree correlation
     `rho_{l,l'} = corr(k^l_i, k^{l'}_i)` over shared nodes (report
     **Pearson and Spearman**), for every layer pair.
   - edge overlap (Jaccard):
     `o_{l,l'} = |E_l ∩ E_{l'}| / |E_l ∪ E_{l'}|`, per layer pair.
   - For GABM-vs-Aarhus, match layer pairs by role
     (`friendship`→Aarhus social layers, `professional`→Work/Coauthor) and
     log the mapping.

**Standardized divergence** per component:
```
D_phi = | phi(Gtheta) - phi(Gstar) | / nullSD_phi(Gstar)
```
`nullSD_phi(Gstar)` = SD of `phi` over the null ensemble of the REAL
target (Section 4).

---

## 4. Null model

- **Configuration model**, preserving the exact degree sequence (per
  layer, for the multiplex). `nx.configuration_model(deg_seq, seed=...)`,
  then collapse to a simple graph (remove self-loops and parallel edges).
- **>= 200 samples** per real target (per layer for multiplex metrics).
- Compute every component on each sample → `nullMean_phi`, `nullSD_phi`.
- The null SD is the standardizer in `D_phi`.

---

## 5. Baseline to beat — degree-only

- **RBF-kernel MMD** between degree sequences of `Gtheta` and `Gstar`:
  Gaussian kernel `k(x,y)=exp(-||x-y||^2 / (2*gamma^2))`, squared MMD as
  in Gretton et al. (2012). Set `gamma` by the median heuristic; log it.
- **Two-sample KS test** on the degree sequences:
  `scipy.stats.ks_2samp` → record D statistic and p-value.
- Interpretation: small MMD + non-significant KS ⇒ baseline "PASS".

---

## 6. Headline analysis (report measured numbers; do NOT presuppose)

Produce a single comparison: degree-distribution distance (baseline) vs.
the per-component standardized divergences `D_phi`. For each component on
each target, state whether `D_phi` lies inside or outside the null band
(use the empirical 95th percentile of
`|phi(null)-phi(Gstar)|/nullSD_phi` as the threshold line; also report the
simple `D_phi > 2` reference). State, with actual numbers, whether the
degree-only baseline PASSES while assortativity / inter-layer / spectral
components FAIL. If no such discordance appears, report that as a null
result.

---

## 7. Required outputs (exact filenames)

- `results/sfp_results.json` — every raw and standardized value: for each
  target and component, `{phi_real, phi_sim, null_mean, null_sd, D_phi,
  threshold_95}`; multiplex entries keyed by layer pair; include the
  number of null samples and all seeds.
- `results/degree_baseline.json` — `{mmd2, gamma, ks_stat, ks_pvalue}` per
  target, plus the baseline PASS/FAIL verdict.
- `figures/sfp_profile.pdf` — per-component standardized-divergence bar
  chart with a horizontal null-threshold line.
- `figures/degree_vs_structure.pdf` — degree-distance vs. structural-
  divergence contrast.
- `EXPERIMENT_LOG.md` — dataset download provenance (URLs tried, which
  succeeded), any documented fallback substitution, LLM call count vs. the
  1000 cap, prompt templates, temperature, and all seeds.

Place `results/` and `figures/` under `experiments/`.

---

## 8. Numbers the paper still needs (\TODO markers in main.tex)

After the run, surface, for hand-off into `paper/main.tex`:
`r_deg`, `r_a`, `beta`, `lambda_2`, `p_c` (real, sim, nullSD, D) for both
targets; `rho` and `o` per layer pair for the multiplex; the baseline MMD,
gamma, KS D and p-value; and the one-line diagnostic verdict.
