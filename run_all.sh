#!/usr/bin/env bash
# Run the whole comparison: install, tests, noise-free comparison, tuning, noise sweeps, timing, figures.
#
#   ./run_all.sh               full run (about 40 minutes on 2 cores, less with more)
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
  echo "== 1/7 tests"
  python -m pytest -q
fi

rm -f results/*.csv results/*.json results/*.png
cd experiments

if [[ "$QUICK" == "1" ]]; then
  TUNE=(--lam-alpha-eps 1 3 --dither 3 --seeds 1 --t-end 1)
  NOISE=(--eps 0 0.002 --seeds 1 --t-end 1)
  TIMING=(--n-data 250 --horizons 50 --t-end 0.3)
else
  TUNE=(--seeds 5 --t-end 4)   # tuning seeds 100..104, disjoint from the evaluation seeds 0..
  NOISE=(--seeds 10 --t-end 8)
  TIMING=()
fi

echo "== 2/7 noise-free comparison on the linearised plant"
python run_tier1_lti.py

echo "== 3/7 choosing the regularisation weight of the data-driven MPC (nonlinear plant, tuning seeds)"
python tune_ddmpc.py --workers "$WORKERS" "${TUNE[@]}"
read -r LAM DITHER < <(python pick_best.py)
echo "chosen settings: lam_alpha_eps=$LAM dither=$DITHER"

echo "== 4/7 noise sweep (nonlinear plant)"
python run_noise.py --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${NOISE[@]}"

echo "== 5/7 noise sweep on the linearised plant (control experiment)"
python run_noise.py --plant lti --out noise_lti --workers "$WORKERS" --lam-alpha-eps "$LAM" --dither "$DITHER" "${NOISE[@]}"

echo "== 6/7 timing (run alone: parallel jobs would distort it)"
python run_timing.py "${TIMING[@]}"

echo "== 7/7 figures"
python make_figures.py

echo "done. Results in $(cd .. && pwd)/results"
