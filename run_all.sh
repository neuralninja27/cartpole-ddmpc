#!/usr/bin/env bash
# Run the whole project: install, tests, theory check, tuning, sweeps, timing, figures.
#
#   ./run_all.sh               full run (long: about 1 hour on 2 cores, less with more)
#   QUICK=1 ./run_all.sh       tiny settings to check that everything runs (results are not meaningful)
#   SKIP_TESTS=1 ./run_all.sh  skip pytest (about 1 minute)
#   WORKERS=8 ./run_all.sh     number of parallel processes (default: all cores)
#
# Results are written to results/. Old CSVs and figures are deleted first so that no stale file survives.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# A system Python with ROS or other site-packages can break pytest and imports: ignore it.
unset PYTHONPATH
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

WORKERS="${WORKERS:-$(nproc 2>/dev/null || echo 2)}"
QUICK="${QUICK:-0}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  [[ -d .venv ]] || python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e ".[test]"
mkdir -p results
python - > results/environment.txt <<'PY'
import platform
from importlib.metadata import version

print("python", platform.python_version())
for pkg in ("numpy", "scipy", "cvxpy", "clarabel", "pandas", "matplotlib", "pytest"):
    print(pkg, version(pkg))
PY

if [[ "${SKIP_TESTS:-0}" != "1" && "$QUICK" != "1" ]]; then
  echo "== 1/10 tests"
  python -m pytest -q
fi

rm -f results/*.csv results/*.json results/*.png
cd experiments

if [[ "$QUICK" == "1" ]]; then
  TUNE=(--lam-alpha-eps 1 3 --dither 3 --seeds 1 --t-end 1)
  ROA=(--theta0 0.1 0.5 --seeds 1 --t-end 1)
  NOISE=(--eps 0 0.002 --seeds 1 --t-end 1)
  TIMING=(--n-data 250 --horizons 50 --t-end 0.3)
  DIAG=(--seeds 2 --eps 0.005 --t-end 1)
  RIDGE=(--seeds 16 5 --lam-alpha-eps 1 10 --t-end 1)
else
  TUNE=(--seeds 5 --t-end 4)   # tuning seeds 100..104, disjoint from the evaluation seeds 0..
  ROA=(--seeds 5 --t-end 8)
  NOISE=(--seeds 10 --t-end 8)
  TIMING=()
  DIAG=(--seeds 30 --t-end 8)
  RIDGE=(--t-end 8)            # seeds 16 11 4 0 5 23: worst and best noise-free draws of the seed diagnostic
fi

echo "== 2/10 theory check on the LTI plant"
python run_tier1_lti.py

echo "== 3/10 tuning the robust scheme (nonlinear plant)"
python tune_ddmpc.py --workers "$WORKERS" "${TUNE[@]}"
read -r LAM DITHER < <(python pick_best.py)
echo "tuned settings: lam_alpha_eps=$LAM dither=$DITHER"

echo "== 4/10 region of attraction"
python run_roa.py --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${ROA[@]}"

echo "== 5/10 noise sweep"
python run_noise.py --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${NOISE[@]}"

echo "== 6/10 noise sweep on the LINEAR plant (control experiment)"
python run_noise.py --plant lti --out noise_lti --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${NOISE[@]}"

echo "== 7/10 seed diagnostic (does the data draw explain the failures?)"
python seed_diagnostic.py --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${DIAG[@]}"

echo "== 8/10 ridge check (mechanism check on selected noise-free draws of the seed diagnostic)"
python ridge_check.py --workers "$WORKERS" --dither "$DITHER" "${RIDGE[@]}"

echo "== 9/10 timing (run alone: parallel jobs would distort it)"
python run_timing.py "${TIMING[@]}"

echo "== 10/10 figures"
python make_figures.py

echo "done. Results in $(cd .. && pwd)/results"