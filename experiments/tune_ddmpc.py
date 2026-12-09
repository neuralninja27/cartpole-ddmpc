"""Tune the robust data-driven MPC on the nonlinear plant: sweep lam_alpha_eps x dither x seeds.

Report every setting, including the ones that fail: the pattern of failures is a result.
Tuning seeds are SEED_OFFSET + 0..seeds-1 (default 100..), disjoint from the evaluation seeds 0.. used by
run_noise.py, run_roa.py and seed_diagnostic.py, so the tuned setting is not evaluated on its own tuning data.
Writes results/tuning.csv.
"""
from __future__ import annotations

import argparse

from common import ROBUST_DEFAULT, run_many, save_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-alpha-eps", type=float, nargs="+", default=[0.3, 1.0, 3.0, 10.0])
    ap.add_argument("--dither", type=float, nargs="+", default=[1.0, 3.0])
    ap.add_argument("--lam-sigma", type=float, default=ROBUST_DEFAULT["lam_sigma"])
    ap.add_argument("--eps", type=float, default=0.002)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=100, help="first tuning seed (evaluation uses 0..)")
    ap.add_argument("--theta0", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=4.0)
    ap.add_argument("--n-step", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    specs = [dict(controller="ddmpc", plant="nl", theta0=args.theta0, noise_bound=args.eps, seed=args.seed_offset + s,
                  t_end=args.t_end, n_step=args.n_step, dither=d,
                  robust={"lam_alpha_eps": a, "lam_sigma": args.lam_sigma})
             for a in args.lam_alpha_eps for d in args.dither for s in range(args.seeds)]
    save_rows(run_many(specs, args.workers, "tune"), "tuning")


if __name__ == "__main__":
    main()
