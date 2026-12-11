#!/usr/bin/env bash
# Reproduce data, model, evaluation and figures. Run from the repository root.
# --quick: skip the long jobs and use the shipped result files.
set -e
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
QUICK=0; [ "$1" = "--quick" ] && QUICK=1
mkdir -p figures
echo "[1/6] ingest raw data"; python3 nist_density_ingest.py; python3 nist_viscosity_ingest.py; python3 coauthor_ingest.py
echo "[2/6] train model";     python3 eq_model.py
echo "[3/6] example equations"; python3 predict_equations_demo.py
if [ $QUICK = 0 ]; then
  echo "[4/6] evaluation"
  for k in rho mu transfer equations; do python3 revision_eval.py $k; done
  python3 chemsys_eval.py; python3 mstdb_compare.py
  # model selection record (tuning seeds 0-2 only): python3 tune_round1.py rho; python3 tune_round1.py mu; python3 tune_round2.py
  python3 eval_cpk.py; python3 eval_lit_baselines.py
  for p in nist gp literature design external scenarios coauthor; do python3 extra_checks.py $p; done
  echo "[5/6] screening and active learning"
  python3 run_design.py; python3 run_al.py 0 12; python3 run_al.py agg 0 12
else echo "[4-5/6] skipped (--quick): using shipped results_be/*.pkl"; fi
echo "[6/6] figures"; python3 scripts/make_figs.py figures
echo "done"
