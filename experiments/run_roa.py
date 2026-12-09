"""Tier 2a: region of attraction on the NONLINEAR cart-pole (noise-free), sweep of the initial angle.

The data-driven MPC uses the robust scheme (the nominal scheme is infeasible on a nonlinear plant: the
measured past leaves the exact LTI trajectory subspace). Its parameters come from --lam-alpha-eps /
--lam-sigma (tune them first with tune_ddmpc.py). A run counts as failed when |theta| exceeds --theta-fail (default pi/2, NOT the pi/9 of the other experiments:
with pi/9 every start above 0.35 rad fails at once and the sweep says nothing). The data draw changes with the
seed, so use several seeds. Writes results/roa.csv.
"""
from __future__ import annotations

import argparse

import numpy as np

from common import CONTROLLERS, ROBUST_DEFAULT, run_many, save_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta0", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    ap.add_argument("--seeds", type=int, default=5, help="data/noise seeds per initial angle")
    ap.add_argument("--t-end", type=float, default=4.0)
    ap.add_argument("--theta-fail", type=float, default=float(np.pi / 2), help="failure angle for this sweep [rad]")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-step", type=int, default=4, help="re-solve period of the data-driven MPC (4 = n-step scheme)")
    ap.add_argument("--lam-alpha-eps", type=float, default=ROBUST_DEFAULT["lam_alpha_eps"])
    ap.add_argument("--lam-sigma", type=float, default=ROBUST_DEFAULT["lam_sigma"])
    ap.add_argument("--dither", type=float, default=1.0)
    ap.add_argument("--controllers", nargs="+", default=list(CONTROLLERS))
    args = ap.parse_args()

    robust = {"lam_alpha_eps": args.lam_alpha_eps, "lam_sigma": args.lam_sigma}
    specs = [dict(controller=c, plant="nl", theta0=th, noise_bound=0.0, seed=s, t_end=args.t_end,
                  n_step=args.n_step, robust=robust if c == "ddmpc" else None, dither=args.dither,
                  theta_fail=args.theta_fail)
             for th in args.theta0 for s in range(args.seeds) for c in args.controllers]
    save_rows(run_many(specs, args.workers, "roa"), "roa")


if __name__ == "__main__":
    main()
