"""Computation cost: median solve time per control step vs data length N and prediction length L.

Robust data-driven MPC with noisy data (eps_bar = 0.002) on the LTI plant, MPC (terminal equality, horizon L - n) for
reference. Noisy data matter: with noise-free LTI data the stacked Hankel matrix has rank n + m(L + n)
whatever N is, so the rank-reduced QP in data_driven_mpc.py hides the effect of N. With noise the rank grows
with N until it saturates at (m + p)(L + n), the number of rows of the stacked Hankel matrix.
Writes results/timing.csv.
"""
from __future__ import annotations

import argparse

import pandas as pd
from common import L, N_DATA, RESULTS, ROBUST_DEFAULT, run_trial


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-data", type=int, nargs="+", default=[250, 400, 600, 800])
    ap.add_argument("--horizons", type=int, nargs="+", default=[50, 75, 100, 125])
    ap.add_argument("--t-end", type=float, default=0.6, help="short run: only solve times matter here")
    args = ap.parse_args()

    rows = []
    sweeps = [("N", n, L, n) for n in args.n_data] + [("L", h, h, N_DATA) for h in args.horizons]
    for var, value, horizon, n_data in sweeps:
        for c in ("ddmpc", "mpc_te"):
            r = run_trial(dict(controller=c, plant="lti", theta0=0.1, noise_bound=0.002, seed=0,
                               t_end=args.t_end, L=horizon, n_data=n_data,
                               robust=ROBUST_DEFAULT if c == "ddmpc" else None))
            rows.append({"controller": c, "sweep": var, "value": value, "L": horizon, "n_data": n_data,
                         "median_ms": r.get("solve_median_ms"), "max_ms": r.get("solve_max_ms"),
                         "error": r.get("error")})
            print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "timing.csv", index=False)


if __name__ == "__main__":
    main()
