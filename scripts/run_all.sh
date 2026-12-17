#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
SITES="DKA_site_3 DKA_site_8 DKA_site_10 DKA_site_11 DKA_site_12 DKA_site_13 DKA_site_14 DKA_site_16A DKA_site_19 DKA_site_20 DKA_site_23"
python -m pytest -q tests
python code/prepare.py --workers 2 --sites $SITES
mkdir -p runs/phase2
python code/phase2/sim_bench.py --workers 2
python - <<'PY'
import sys; sys.path[:0] = ["code", "code/phase2"]
import rul_fy as F, glr, simulate as S
V = {"glr": glr.GLRConfig(), "glrN": glr.GLRConfig(gain=30, alarm_stat="nested")}
F.run(S.CFG["test_seeds"], V).to_csv("runs/phase2/fy_test_v1.csv.gz", index=False)
PY
python code/phase2/real_fy.py
python code/phase2/paper_tables.py
python code/phase2/make_figures.py
python - <<'PY'
import sys; sys.path[:0] = ["code", "code/phase2"]
import make_figures as M; M.fig_method()
PY
echo "Done: tables and figures in results/paper/"
