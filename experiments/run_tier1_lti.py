"""Tier 1: noise-free linearised cart-pole. Validates the implementations against theory.

Expected (and checked numerically):
  * nominal data-driven MPC == model-based MPC with terminal equality (same Q, R, horizon L - n):
    equivalence for deterministic LTI systems (cf. Coulson et al., 2019)
  * LQR == MPC with LQR terminal cost while the input is unsaturated
  * the cost decay J*(t+1) <= J*(t) - l(u_t, y_t) of Berberich et al. eq. (4) holds for the data-driven MPC
Note LQR and MPC-TE are *different* controllers (infinite horizon vs finite horizon with x_N = 0).

Writes results/tier1_traj.csv, tier1_metrics.csv, tier1_checks.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from common import CONTROLLERS, DT, N_STATES, Q, R, RESULTS, U_MAX, run_many, save_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta0", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=3.0)
    args = ap.parse_args()

    specs = [dict(controller=c, plant="lti", theta0=args.theta0, noise_bound=0.0, seed=0,
                  t_end=args.t_end, return_traj=True) for c in CONTROLLERS]
    rows = run_many(specs, label="tier1")
    save_rows(rows, "tier1_metrics")

    traj, by = [], {}
    for r in rows:
        xs, us = r["traj"]
        by[r["controller"]] = (xs, us, r)
        for k in range(len(us)):
            traj.append({"controller": r["controller"], "t": k * DT, **{f"x{i}": xs[k, i] for i in range(4)},
                         "u": us[k]})
    pd.DataFrame(traj).to_csv(RESULTS / "tier1_traj.csv", index=False)

    # --- numerical checks -------------------------------------------------------------------
    def max_diff(a: str, b: str, which: int) -> float:
        n = min(len(by[a][which]), len(by[b][which]))
        return float(np.max(np.abs(by[a][which][:n] - by[b][which][:n])))

    xs_d, us_d, row_d = by["ddmpc"]
    J = np.array(row_d["costs"])
    t = np.arange(N_STATES, N_STATES + len(J))
    stage = np.einsum("ti,ij,tj->t", xs_d[t], Q, xs_d[t]) + R[0, 0] * us_d[t] ** 2
    violation = float(np.max(J[1:] - (J[:-1] - stage[:-1])))
    checks = {
        "max_abs_u_ddmpc_minus_mpc_te": max_diff("ddmpc", "mpc_te", 1),
        "max_abs_x_ddmpc_minus_mpc_te": max_diff("ddmpc", "mpc_te", 0),
        "max_abs_u_lqr_minus_mpc_lqr": max_diff("lqr", "mpc_lqr", 1),
        "max_abs_u_lqr_minus_mpc_te": max_diff("lqr", "mpc_te", 1),
        "eq4_worst_violation": violation,
        "u_max_reached_by_any": bool(max(np.abs(by[c][1]).max() for c in by) >= U_MAX - 1e-9),
    }
    (RESULTS / "tier1_checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
