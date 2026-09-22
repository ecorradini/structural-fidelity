# Structural-Fidelity Profile (SFP) — experiments

Code, data pointers and result files for the paper *The Structural-Fidelity
Profile: A Null-Calibrated, Multiplex-Aware Diagnostic Suite for LLM-Agent
Network Simulations* (Cauteruccio & Corradini, submitted to *Data Mining and
Knowledge Discovery*).

The SFP scores a simulated multiplex network against a real target along five
null-calibrated components (assortativity S1, inter-layer coupling S2,
community overlap S3, friendship-paradox magnitude S4, spectral/robustness
structure S5), each read against a null floor, a block-model reference and a
bootstrapped real-vs-real floor with one probabilistic decision rule.

## Layout

```
src/sfp/            library: metrics, nulls, floor, classical (DCSBM), cmsbm,
                    baselines (degree-MMD, IDGG, clustering-MMD, NetLSD,
                    Portrait, D-measure via netrd), rewire (Xulvi-Brunet–Sokolov),
                    data (CoMuNe loaders), gabm (LLM client with cache),
                    gabm_lazega (aligned, density-matched GABM)
run_e0_calibration.py      E0  null-scale consistency + anchors on CS-Aarhus / Lazega
run_e2c_full_baselines.py  E1/E1b degree-blindness witness vs all baselines
run_e3.py                  E2  identifiability rate (part 1)
run_e3_threetier.py        E2  three-tier separation (part 2)
run_e4_lazega.py           E3  LLM-GABM grid on Lazega (needs an OpenAI key)
run_e4_controls.py         E3  random nominator, degree-sequence control, floor inflation (LLM-free)
run_e4_homophily_control.py E3 attribute-similarity nominator anchor (LLM-free)
run_e4_baseline_calibration.py E3 every baseline with the same null, floor and rule (LLM-free)
run_e4_anova_perm.py       E3  permutation two-factor analysis of the grid (LLM-free)
make_tables_e4_v2.py       E3  LaTeX rows for the revised tables (two-sided rule, anchors, baselines)
make_appendix_e4.py        E3  appendix tables (per-seed ranks, per-layer verdicts, per-attribute divergences)
run_e4_s3_detectors.py     E3  S3 sensitivity to the community detector (LLM-free)
run_e4_overlap.py          E3  edge-level overlap (memorization check) and D_beta/D_rdeg correlation (LLM-free)
run_scalability.py         E5  cost vs n on synthetic multiplexes
make_tables_e4.py          LaTeX rows / key numbers for the E3 section
make_figures_v2.py         all paper figures (written to ../paper/figures)
results/                   every number in the paper is read from these files
data/                      downloaded on first use (see below)
sims/oasis/                OASIS pilot (E4): run_pilot.py, extract_multiplex.py
theory/                    numerical checks of Proposition 4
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
./make_all.sh            # E0, E1/E1b, E2, E5, tables, figures
```

E3 needs an OpenAI key in `../.env` as `OPENAI_KEY=...`. All prompts and
responses of the reported runs are cached in `results/llm_cache.jsonl`, so the
grid re-runs deterministically without any API call:

```bash
python3 run_e4_lazega.py --dry-run --phase all      # offline mock LLM: pipeline test + exact prompt counts
python3 run_e4_lazega.py --phase all                # real run (served from the cache when available)
python3 make_tables_e4.py && python3 make_figures_v2.py gabm modelsize
```

Token accounting of every run is appended to `results/gabm_lazega/token_log.jsonl`.

## Results map (paper → files)

| Paper | File |
|---|---|
| E0 calibration table, Fig. 1 (`calibration_falsefail.pdf`) | `results/calibration_v2/false_fail.json` |
| Sandwich anchors table, Fig. 2 (`sandwich.pdf`) | `results/gabm_lazega/sandwich.json`, `verdicts.json`, `controls.json`, `controls_homophily.json`, `target.json` |
| E1/E1b witness table, Figs. 3–4 (`sensitivity_sweep.pdf`, `sensitivity_noncanonical.pdf`) | `results/sensitivity_full/*_sweep.csv`, `summary.json`, `baselines_nullsd.json` |
| E2 rate table, Fig. 5 (`identifiability_rmse.pdf`) | `results/identifiability/summary.json` |
| E2 three-tier table, Fig. 6 (`identifiability_threetier.pdf`) | `results/identifiability/threetier.json` (`threetier_fixed.json` for fixed block sizes) |
| E3 tables (grid, layers, ANOVA, degree control, detectors, baselines, model sub-study, appendix), Figs. 7–8 (`gabm_profiles.pdf`, `model_size.pdf`) | `results/gabm_lazega/verdicts.json`, `controls.json`, `controls_homophily.json`, `baselines_calibrated.json`, `anova_perm.json`, `s3_detectors.json`, `overlap.json`, `profiles*.csv`, `graphs/*.json` |
| E4 OASIS pilot table | `results/oasis/sfp_profile.json` |
| E5 cost table, Fig. 9 (`scalability.pdf`) | `results/scalability/timings.json` |

Script names keep their original experiment numbers; the paper numbers the experiments E0 (calibration), E1/E1b (witness), E2 (identifiability), E3 (GABM grid), E4 (OASIS pilot) and E5 (cost).

## Citation

Please cite the paper (reference to be added on acceptance) and the archived
release of this repository (Zenodo DOI to be added).
