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
run_e2c_full_baselines.py  E2/E2b degree-blindness witness vs all baselines
run_e3.py                  E3  identifiability rate (part 1)
run_e3_threetier.py        E3  three-tier separation (part 2)
run_e4_lazega.py           E4  LLM-GABM grid on Lazega (needs an OpenAI key)
run_scalability.py         E6  cost vs n on synthetic multiplexes
make_tables_e4.py          LaTeX rows / key numbers for the E4 section
make_figures_v2.py         all paper figures (written to ../paper/figures)
results/                   every number in the paper is read from these files
data/                      downloaded on first use (see below)
sims/oasis/                OASIS pilot (E5): run_pilot.py, extract_multiplex.py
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

Everything except E4 and E5 is LLM-free and runs in minutes on a laptop:

```bash
./make_all.sh            # E0, E2/E2b, E3, E6, tables, figures
```

E4 needs an OpenAI key in `../.env` as `OPENAI_KEY=...`. All prompts and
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
| Table 1, Fig. 1 (E0 calibration) | `results/calibration_v2/false_fail.json` |
| Table 2, Fig. 2 (sandwich, Lazega) | `results/gabm_lazega/sandwich.json`, `target.json` |
| Table 3, Figs. 3–4 (E2, E2b) | `results/sensitivity_full/*_sweep.csv`, `summary.json` |
| Table 4, Fig. 5a (E3 rate) | `results/identifiability/summary.json` |
| Table 5, Fig. 5b (E3 three tiers) | `results/identifiability/threetier.json` |
| Tables 6–8, Figs. 6–7 (E4) | `results/gabm_lazega/verdicts.json`, `profiles*.csv`, `graphs/*.json` |
| Table 9 (E5 OASIS pilot) | `results/oasis/sfp_profile.json` |
| Table 10, Fig. 8 (E6) | `results/scalability/timings.json` |

## Citation

Please cite the paper (reference to be added on acceptance) and the archived
release of this repository (Zenodo DOI to be added).
