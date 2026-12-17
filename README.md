# Structural-Fidelity Profile (SFP) — experiments

Code, data pointers and result files for the paper *The Structural-Fidelity
Profile: A Null-Calibrated, Multiplex-Aware Diagnostic Suite for LLM-Agent
Network Simulations* (Cauteruccio & Corradini, submitted to *Data Mining and
Knowledge Discovery*).

The SFP scores a simulated multiplex network against a real target along five
null-calibrated components (assortativity S1, inter-layer coupling S2,
community overlap S3, friendship-paradox magnitude S4, spectral/robustness
structure S5), each read against a null floor, a block-model reference and a
resampled real-vs-real floor with one decision rule.

## Layout

```
src/sfp/            library: metrics, nulls, floor, classical (DCSBM), cmsbm,
                    baselines (degree-MMD, IDGG, clustering-MMD, NetLSD,
                    Portrait, D-measure via netrd), rewire (Xulvi-Brunet–Sokolov),
                    data (CoMuNe loaders), gabm (LLM client with cache),
                    gabm_lazega (aligned, density-matched GABM)
run_e0_calibration.py      E0  calibration check + anchors on CS-Aarhus / Lazega
run_e2c_full_baselines.py  E1  degree-blindness witness vs all baselines (CS-Aarhus lunch, ASNR macaque)
run_e3.py                  E2  identifiability rate (part 1)
run_e3_threetier.py        E2  three-tier separation (part 2)
run_e4_lazega.py           E3  LLM-GABM grid on Lazega (needs an OpenAI key); SFP_HARNESS=outdeg|equal selects the nomination budgets
run_e4_controls.py         E3  random nominator, degree-sequence control, floor inflation (LLM-free)
run_e4_homophily_control.py E3 attribute-similarity nominator anchor (LLM-free)
run_e4_baseline_calibration.py E3 every baseline with the same null, floor and rule (LLM-free)
run_e4_anova_perm.py       E3  permutation two-factor analysis of the grid (LLM-free)
make_tables_e4_v2.py       E3  LaTeX rows for the revised tables (two-sided rule, anchors, baselines)
make_appendix_e4.py        E3  appendix tables (per-seed ranks, per-layer verdicts, per-attribute divergences)
run_e4_s3_detectors.py     E3  S3 sensitivity to the community detector (LLM-free)
run_e4_overlap.py          E3  edge-level overlap (memorization check) and D_beta/D_rdeg correlation (LLM-free)
run_e4_variants.py         E3  control runs: out-degree budgets (+ random/similarity anchors), permuted attributes, neutral labels, extra seeds (LLM-free analysis)
make_tables_e4_variants.py E3  LaTeX rows for the control runs on the first harness
run_e4_nominations.py      E3  who receives the nominations (spread, identifier preference, status hierarchy) (LLM-free)
run_scalability.py         cost vs n on synthetic multiplexes (Section 5.6)
make_tables_e4.py          LaTeX rows / key numbers for the E3 section
make_figures_v2.py         all paper figures (written to ../paper/figures; the versions used in the paper are copied in figures/)
results/                   every number in the paper is read from these files
data/                      downloaded on first use (see below)
sims/oasis/                OASIS (E4): run_scale.py (1,000 agents, metered token budget), run_pilot.py, extract_multiplex.py
theory/                    numerical checks of the identifiability proposition (Proposition 1 in the paper)
```

Legacy scripts from the first design (`run_e4.py` on CS-Aarhus with synthetic
personas, `run_e0b_floor_bootstrap.py`, `run_e2b_noncanonical.py`,
`run_e3b_ks_nsweep.py`, `src/run_e2_sensitivity.py`) are kept for provenance;
their results live in `results/gabm`, `results/calibration`,
`results/sensitivity*` and are not used in the paper.

## Install

Python 3.12 (3.11 works). Versions pinned in `requirements.txt`.

```bash
python3 -m pip install -r requirements.txt
```

Datasets are fetched automatically by `src/sfp/data.py` on first use into
`data/` (CoMuNe Lab: CS-Aarhus, Lazega; the ASNR macaque graphml must be
downloaded once from Zenodo `10.5281/zenodo.14168300`, network 753, into
`data/asnr_raw/Network_753.graphml`).

## Reproduce

Everything except E3 and E4 is LLM-free and runs in minutes on a laptop:

```bash
./make_all.sh            # E0, E1, E2, cost, tables, figures
```

E3 needs an OpenAI key in `../.env` as `OPENAI_KEY=...`. All prompts and
responses of the reported runs are cached in `results/llm_cache.jsonl`, so the
grid re-runs deterministically without any API call. Every E3 script reads the
nomination harness from the environment: `SFP_HARNESS=outdeg` (budgets
proportional to each lawyer's real out-degree, the harness reported in the
paper; results in `results/gabm_lazega_outdeg`) or `SFP_HARNESS=equal` (the
first harness, equal budgets; `results/gabm_lazega`, the default):

```bash
export SFP_HARNESS=outdeg
python3 run_e4_lazega.py --dry-run --phase all      # offline mock LLM: pipeline test + exact prompt counts
python3 run_e4_lazega.py --phase all                # real run (served from the cache when available)
SFP_HARNESS=equal python3 run_e4_lazega.py --phase variants   # controls on the first harness (permuted attributes, neutral labels, extra seeds)
python3 make_tables_e4.py && python3 make_figures_v2.py gabm modelsize
```

Token accounting of every run is appended to `results/gabm_lazega/token_log.jsonl`.

## Results map (paper → files)

Numbers refer to the article and to its Online Resource 1 (tables and figures
with the prefix S). Table S11 of the Online Resource lists the file behind
every table, figure and number quoted in the text.

| Paper | File |
|---|---|
| Table 1 (E0 calibration check), Fig. S1 | `results/calibration_v2/false_fail.json` |
| Table 2 (E0 sandwich anchors), Fig. S2 | `results/gabm_lazega_outdeg/sandwich.json`, `verdicts.json`, `controls.json`, `controls_homophily.json`, `target.json` |
| Table 3, Fig. 1, Table S1, Fig. S3 (E1 witness) | `results/sensitivity_full/*_sweep.csv`, `summary.json`, `baselines_nullsd.json` |
| Fig. 2 and the RMSE values (E2 rate) | `results/identifiability/summary.json`, `rmse_vs_n.csv` |
| Table 4, Fig. S4 (E2 three tiers) | `results/identifiability/threetier.json`, `threetier_fixed.json` (fixed block sizes) |
| Tables 5 and 7, Fig. 3, Tables S2–S7, Fig. S5, Note S3 (E3, out-degree budgets) | `results/gabm_lazega_outdeg/verdicts.json`, `controls.json`, `controls_homophily.json`, `baselines_calibrated.json`, `anova_perm.json`, `s3_detectors.json`, `overlap.json`, `bandwidth.json`, `nominations.json`, `profiles*.csv`, `graphs/*.json` |
| Table 6, Tables S8–S9 (E3, first harness and memorization controls) | `results/gabm_lazega/verdicts.json`, `controls.json`, `variants.json`, `graphs/*.json`, `variants/graphs/*.json` |
| Table 8 (E4 OASIS run) | `results/oasis/sfp_profile_scale1000.json` (pilot: `sfp_profile_pilot.json`); run: `sims/oasis/results/summary_scale.json`, `token_ledger.jsonl`, `edges_scale/` |
| Cost (Section 5.6), Table S10, Fig. S6 | `results/scalability/timings.json` |

Script and result names keep their original experiment numbers; the paper
numbers the experiments E0 (calibration and anchors), E1 (degree-blindness
witness), E2 (identifiability), E3 (GABM grid on Lazega) and E4 (OASIS run),
followed by a section on cost. The identifiability result is Proposition 1 of
the paper; the files in `theory/` keep its earlier number (4).

Simulated multiplexes (edge lists), cached LLM prompts and responses
(`results/llm_cache.jsonl`), null and floor summaries and every result file
are in this repository. The raw datasets are public and are downloaded on
first use (see Install).

## Citation

Please cite the paper (reference to be added on acceptance).
