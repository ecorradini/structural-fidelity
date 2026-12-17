#!/usr/bin/env bash
# Rebuild every LLM-free result, all paper figures and the E3 tables from the
# cached/saved runs. Run from the experiments/ directory.
set -euo pipefail
cd "$(dirname "$0")"
python3 run_e0_calibration.py            # results/calibration_v2 (about 10 min)
python3 run_e2c_full_baselines.py        # results/sensitivity_full (about 20 s)
python3 run_e3.py                        # results/identifiability/summary.json (rate)
python3 run_e3_threetier.py              # results/identifiability/threetier.json (about 20 min)
python3 run_scalability.py               # results/scalability (about 5 min)
# E3 (GABM on Lazega) for both nomination harnesses: SFP_HARNESS=outdeg is the one
# reported in the paper (results/gabm_lazega_outdeg), SFP_HARNESS=equal the first
# harness (results/gabm_lazega). Every step reads saved graphs; no LLM call.
for h in outdeg equal; do
  export SFP_HARNESS=$h
  R=$(python3 -c "import run_e4_lazega as E; print(E.RESULTS)")
  python3 run_e4_lazega.py --phase analysis   # verdicts from the saved simulated graphs
  python3 run_e4_controls.py               # random nominator, degree-sequence control, floor inflation
  python3 run_e4_homophily_control.py      # attribute-similarity nominator anchor
  python3 run_e4_baseline_calibration.py   # every baseline with the same null, floor and rule
  python3 make_tables_e4_v2.py > "$R/tables_e4_v2.txt"
  python3 run_e4_anova_perm.py             # permutation p-values for the two-factor analysis
  python3 run_e4_s3_detectors.py           # S3 with three community detectors
  python3 run_e4_overlap.py                # edge overlap / memorization check
  python3 run_e4_bandwidth.py              # MMD bandwidth sensitivity
  python3 run_e4_nominations.py            # who receives the nominations
  python3 make_tables_e4.py > "$R/tables_e4.txt"
done
SFP_HARNESS=outdeg python3 run_e4_variants.py   # extra seeds of the borderline verdicts (paper's harness)
export SFP_HARNESS=equal
python3 run_e4_variants.py               # control runs on the first harness: out-degree budgets, permuted attributes, neutral labels, extra seeds
python3 make_tables_e4_variants.py > results/gabm_lazega/tables_e4_variants.txt
python3 make_appendix_e4.py              # appendix tables -> ../paper/appendix_e4detail.tex (both harnesses)
python3 run_e5_oasis.py --label pilot     # E4: fingerprint of the 111-agent OASIS pilot (results/oasis/sfp_profile_pilot.json)
python3 run_e5_oasis.py --edges sims/oasis/results/edges_scale --profiles sims/oasis/results/profiles_scale.csv --label scale1000   # E4: 1,000-agent run
python3 make_figures_v2.py               # calibration, sandwich, sweeps, scalability
python3 make_figures_v2.py threetier rmse gabm modelsize
echo "done"
