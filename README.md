# Experiment Roadmap — Structural-Fidelity Profile (SFP)

This folder will hold the code and artifacts for the SFP paper. **No code
yet** — this README is the implementation plan derived from the paper's
Methodology, Data, Baselines, Ablations, and Staged Plan. It defines the
directory layout, the per-stage scripts with their inputs/outputs, the
datasets to fetch, and the go/no-go gates.

Pre-registration note: the five SFP components, the per-component null
thresholds, and the hypothesis kill-criteria are fixed *before* any
simulator-cell results are computed (see paper Sections 4, 5, 9).

---

## 1. Proposed directory layout

```
experiments/
  data/
    public/            # downloaded public edge lists (multiplex + single-layer)
      comune/          # CoMuNe / De Domenico repo: arXiv Twitter, CS-Aarhus, EU-air, FAO trade
      orlando/         # US-2020 + QAnon Twitter slices (S1, S4)
      dynnet/          # Enron / IETF dynamic email networks (temporal stress)
    private/           # authors' Threads + crowd-shipping multiplex (NOT released)
    surrogate/         # synthetic surrogate matching private inter-layer correlation
    synthetic/         # planted CMSBM / configuration-null ground-truth targets
  sims/
    oasis/             # OASIS run configs, launch scripts, raw output -> edge lists
    agentsociety/      # AgentSociety configs (replication-anchor subset)
    gabm/              # own white-box GABM with injectable known tie-formation kernel
    common/            # cell grid definition, seed management, design matrix
  metrics/
    sfp/               # the open-source `sfp` package: S1..S5 + per-component nulls
      components/      # r_deg, r_a, S2 (rho/r-cross/overlap), S3 (NMI/Omega), S4 (beta), S5 (lambda2/pc)
      nulls/           # configuration, dk-2.1, layer-shuffle, label-permute; quantile thresholds
      anchors/         # real-vs-real floor, classical-SBM fit utilities
      alignment.py     # alignment-free vs alignment-dependent tagging (Definition 0)
    baselines/         # IDGG re-impl, SLALOM-DTW re-impl, deg-MMD, native OASIS/AgentSociety metrics
    control/           # deliberately-useless high-resolution control metric (random-feature MMD)
  analysis/
    calibration/       # Stage 0 false-FAIL rates, variance-decomposition, power analysis
    discordance/       # threshold-sweep, Kendall-tau, Wilson-bound prevalence
    correctness/       # H3b TPR/FPR on GABM + CMSBM ground-truth cells
    ablations/         # persona / recommender / scale / prompt / drift / detector / w-p sweep
  results/
    tables/            # generated booktabs CSV/TeX (-> paper Table 1)
    figures/           # threshold-sweep, sandwich plots (-> paper figures)
    logs/              # full run logs, seeds, budget table
```

Pipeline direction: `sims/*` and `data/*` produce multiplex **edge lists**;
`metrics/*` consume edge lists and emit per-cell component values + PASS/FAIL;
`analysis/*` aggregate across cells; `results/*` are the paper-ready artifacts.

---

## 2. Datasets to fetch

| Dataset | Role | Components | Source |
|---|---|---|---|
| arXiv Twitter multiplex | primary public multiplex | S2, Prop.4 | CoMuNe Lab / De Domenico repo |
| CS-Aarhus social multiplex (5 layers) | primary public multiplex | S2, S3 | CoMuNe Lab; Magnani et al. 2013 |
| EU air-transport multiplex | primary public multiplex | S2, S5 | CoMuNe Lab; Cardillo et al. 2013 |
| FAO trade multiplex | primary public multiplex | S2 | CoMuNe Lab |
| US-2020 + QAnon Twitter slices | attributed single-layer | S1, S4 | Orlando et al. (arXiv:2502.05919) |
| Enron / IETF email networks | temporal / macro-topology stress | drift | dynamic-net stress test (arXiv:2605.12507) |
| Threads multiplex (follow/reply/mention/quote) | confirmatory (private) | S2 | authors' data; release surrogate only |
| Crowd-shipping multiplex (logistic/social) | confirmatory (private) | S5 | authors' data |

Release: public edge lists used + a synthetic surrogate matching the
private slice's inter-layer correlation structure, so Prop. 4 and S2 are
reproducible without the private data.

---

## 3. Per-stage experiments, scripts, inputs/outputs, gates

### Stage 0 — Tooling, calibration & feasibility (weeks 1–5)
- **`metrics/sfp/` implementation** + **`metrics/baselines/`** (IDGG, SLALOM, deg-MMD).
- **`analysis/calibration/false_fail.py`** — in: public multiplex edge list
  (CS-Aarhus / arXiv Twitter) + null ensembles; out: per-component measured
  false-FAIL rate using per-component quantile thresholds.
- **`analysis/calibration/variance_decomp.py`** — in: one OASIS cell at
  n ∈ {2k, 10k, 50k}, multiple seeds; out: within-cell SD of r_a, λ2, p_c;
  minimum n for S5; seed count from power analysis; compute-budget table.
- **`metrics/sfp/anchors/`** — real-vs-real floor (temporal split + node
  subsample) and classical-SBM anchor per public target.
- **Go/no-go:** per-component measured false-FAIL rate within [0.02, 0.08];
  else recalibrate per-component quantile thresholds before proceeding.

### Stage 1 — Single-layer reproduction baseline (weeks 5–9)
- **`sims/oasis/` reproduce** one structural phenomenon (friendship paradox
  or attribute assortativity).
- **`metrics/baselines/` reproduction sanity checks** — re-run IDGG/SLALOM
  on the originals' own examples and confirm published numbers before use.
- **Go/no-go:** SFP distinguishes real vs configuration-null AND sits inside
  the real-vs-real floor on public corroboration networks.

### Stage 2 — Validated discordance on single layer (weeks 9–15)
- **`sims/common/grid.py`** — pruned persona {none, demo, demo+psych+hist} ×
  recommender {off, on} × model-size {mid, frontier} (+1 demo 8B row), on
  OASIS + GABM.
- **`analysis/discordance/`** — threshold-sweep + Kendall-τ + Wilson-bound
  prevalence for S1, S3, S4, S5; out: discordance plots/tables.
- **`analysis/correctness/h3b.py`** — TPR/FPR on GABM injected-kernel cells.
- **`metrics/control/`** — random-feature control metric run through the
  identical pipeline (H3c).
- **Go/no-go (H1/H3 kill-criterion):** if simulators sit inside the
  real-vs-real floor on S1 in ≥80% of cells → **pivot to Candidate C**; if
  H3b TPR < 0.9 (failures don't track truth) → reframe (measures resolution,
  not correctness).

### Stage 3 — Multiplex capstone on public data (weeks 15–21)
- **`metrics/sfp/components/s2.py`** + cross-layer FP on public multiplex
  (CoMuNe/Aarhus/FAO) first, then confirmatory on Threads/crowd-shipping.
- **`data/synthetic/cmsbm.py`** + **`analysis/correctness/prop4.py`** —
  instantiate Prop. 4 empirically: constant-degree fiber, ρ-vs-τ monotonicity.
- **`analysis/discordance/partial_rho.py`** — test H2 (S2 not explained by
  single-layer profile via partial Spearman ρ controlling for size).
- **Go/no-go:** S2 outside the real-vs-real floor AND not explained by the
  single-layer profile (partial ρ ≤ 0.7).

### Stage 4 — Theory, ablations, write-up (weeks 21–27)
- **`analysis/ablations/`** — persona-richness rank-correlation (H4);
  recommender on/off (paired, measured-SD power); model-size (2 levels +
  demo); prompt paraphrase (≥3); behavioral drift vs horizon T; structure-only
  contamination control; S3 detector robustness (Louvain/Leiden/Infomap +
  resolution sweep); w-simplex and p ∈ {1,2,∞} invariance of conclusions.
- **`analysis/calibration/reliability.py`** — SFP test–retest ICC ≥ 0.8.
- **Finalize Prop. 1 (split) and Prop. 4 (identifiability).** If Prop. 4
  rates intractable → drop theorem framing, ship as measurement contribution.
- **Release** public edge lists + synthetic surrogate + `sfp` package.
- **Go/no-go:** witness pairs (H5) realized in-grid; else downgrade Obs. 2
  to adversarial-only.

---

## 4. Baselines & comparison outputs (used across stages 1–4)

- **Baselines:** IDGG Social Fidelity Score, SLALOM DTW, MMD-on-degree (RBF) +
  Wasserstein/Fréchet, native OASIS/AgentSociety metrics (modularity,
  clustering, in/out-degree, in-group/out-group reply ρ).
- **Anchors (the sandwich):** null floor < classical SBM < LLM simulators <
  real-vs-real floor. A FAIL is declared only above the real-vs-real floor.
- **Control:** random-feature MMD (high resolution, structurally irrelevant)
  must discord with baselines (H3c) yet fail H3b.
- **Per-cell output row:** [IDGG, SLALOM-DTW, deg-MMD, modularity error,
  control-MMD, S1..S5 with PASS/FAIL vs real-vs-real floor] → `results/tables/`.
- **Threshold-free protocol:** ROC-style SFP-FAIL-rate vs baseline value
  across the full baseline range; Kendall-τ between baseline and SFP orderings
  (target τ < 0.5).

---

## 5. Hypothesis → evidence map (kill-criteria)

| Hyp. | Evidence script | Reject if |
|---|---|---|
| H1 assortativity gap | discordance/ + anchors | S1 inside real-vs-real floor in ≥80% of cells across ≥3 sims, ≥3 datasets |
| H2 multiplex blind spot | partial_rho.py | partial ρ(S2, single-layer) > 0.7, or S2 inside floor in ≥80% |
| H3a prevalence/direction | discordance/ | discordance < 60% or Wilson LB ≤ 0.4 or Kendall τ ≥ 0.5 |
| H3b correctness anchor | correctness/h3b.py | per-component TPR < 0.9 or FPR > 0.08 on ground-truth cells |
| H3c control contrast | control/ | control does NOT discord, or control passes H3b |
| H4 persona/recommender/scale | ablations/ | persona rank-corr with S1 ≥ 0; recommender-on no sig. S3 increase |
| H5 theoretical realizability | analysis over grid | no simulated pair instantiates the witness inequality |

Overall pivot point: if simulators reproduce multiplex assortativity within
the real-vs-real floor (not merely the null), pivot from diagnosis to
intervention (Candidate C).

---

## How to reproduce (minimum-viable SFP run — implemented)

The minimum-viable headline experiment of Paper A is implemented under
`src/` and has been run end to end (see `EXPERIMENT_LOG.md` for the measured
numbers, dataset provenance, LLM call count, and cost). It uses the CS-Aarhus
multiplex (CoMuNe Lab) and the Zachary karate club as real targets and a
minimal gpt-4o-mini GABM as the system under test.

### Prerequisites
- Python 3.10+ with the pinned packages: `pip install -r requirements.txt`.
- OpenAI API key on a line `OPENAI_KEY=...` in the repo-root `.env`
  (`../../.env` relative to this folder). The code parses it itself and passes
  it explicitly to the OpenAI client; it is never printed or written to disk.
- Seed is fixed to 42 in all scripts. LLM hard cap is 1000 calls (the run uses
  322: 2 smoke + 320 GABM).

### Exact commands
```bash
cd "01-structural-fidelity-metric-llm-network-simulations/experiments"

# 0. (one-time) download the CS-Aarhus multiplex from CoMuNe Lab
curl -sL "https://manliodedomenico.com/data/CS-Aarhus_Multiplex_Social.zip" \
     -o data/aarhus_comune.zip
unzip -o data/aarhus_comune.zip -d data/aarhus_raw

# 1. 2-call API smoke test (confirms the key + end-to-end call path)
python3 src/smoke_test.py

# 2. full run: GABM (320 calls) + SFP metrics + null (200 samples) + baseline
python3 src/run_experiment.py

# 3. figures (vector PDF, Agg backend)
python3 src/make_figures.py
```

Reruns are free: every LLM response is cached in `results/llm_cache.jsonl`
keyed by `sha256(prompt)`, so `run_experiment.py` re-reads the cache and spends
$0 (delete the cache to force fresh calls).

### Outputs produced
- `results/sfp_results.json`, `results/degree_baseline.json`,
  `results/gabm_full_meta.json`, `results/run_log.txt`,
  `results/llm_cache.jsonl`
- `figures/sfp_profile.pdf`, `figures/degree_vs_structure.pdf`

### Code map (`src/`)
- `datasets.py` — CS-Aarhus + karate loaders.
- `sfp_metrics.py` — SFP components, configuration-model null, standardized
  divergence + 95th-pct thresholds, RBF-MMD + KS baseline.
- `llm_gabm.py` — minimal GABM, OpenAI client with retry/backoff, budget cap,
  prompt-hash cache.
- `smoke_test.py`, `run_experiment.py`, `make_figures.py` — entry points.
