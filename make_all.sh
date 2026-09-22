#!/usr/bin/env bash
# Rebuild every LLM-free result, all paper figures and the E4 tables from the
# cached/saved runs. Run from the experiments/ directory.
set -euo pipefail
cd "$(dirname "$0")"
python3 run_e0_calibration.py            # results/calibration_v2 (about 10 min)
python3 run_e2c_full_baselines.py        # results/sensitivity_full (about 20 s)
python3 run_e3.py                        # results/identifiability/summary.json (rate)
python3 run_e3_threetier.py              # results/identifiability/threetier.json (about 20 min)
python3 run_scalability.py               # results/scalability (about 5 min)
python3 run_e4_lazega.py --phase analysis   # recompute verdicts from saved simulated graphs (no LLM)
python3 run_e4_controls.py               # random nominator, degree-sequence control, floor inflation (no LLM)
python3 run_e4_homophily_control.py      # attribute-similarity nominator anchor (no LLM)
python3 run_e4_baseline_calibration.py   # every baseline with the same null, floor and rule (no LLM)
python3 make_tables_e4_v2.py > results/gabm_lazega/tables_e4_v2.txt
python3 run_e4_anova_perm.py             # permutation p-values for the two-factor analysis (no LLM)
python3 make_appendix_e4.py              # appendix tables -> ../paper/appendix_e4detail.tex
python3 run_e4_s3_detectors.py           # S3 with three community detectors (no LLM)
python3 run_e4_overlap.py                # edge overlap / memorization check (no LLM)
python3 make_tables_e4.py > results/gabm_lazega/tables_e4.txt
python3 make_figures_v2.py               # calibration, sandwich, sweeps, scalability
python3 make_figures_v2.py threetier rmse gabm modelsize
echo "done"
