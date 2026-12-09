"""Tier 2b: robustness to bounded measurement noise on the NONLINEAR cart-pole.

Sweeps the noise bound eps_bar over several seeds. The same seed gives every controller the same noise
sequence; the data-driven MPC additionally collects its data under noise of the same bound (as in Berberich et al.).
Report success rate and RMS error over seeds, not single runs. Writes results/<--out>.csv (default noise).
Use `--plant lti --out noise_lti` for the control experiment: the same sweep on the linearised plant, which tells
noise/data-draw effects apart from nonlinearity effects.
"""
from __future__ import annotations

import argparse

from common import CONTROLLERS, ROBUST_DEFAULT, run_many, save_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.001, 0.002, 0.005])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--theta0", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=4.0)
    ap.add_argument("--plant", choices=("nl", "lti"), default="nl")
    ap.add_argument("--out", default="noise", help="results file stem")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-step", type=int, default=4)
    ap.add_argument("--lam-alpha-eps", type=float, default=ROBUST_DEFAULT["lam_alpha_eps"])
    ap.add_argument("--lam-sigma", type=float, default=ROBUST_DEFAULT["lam_sigma"])
    ap.add_argument("--dither", type=float, default=1.0)
    ap.add_argument("--controllers", nargs="+", default=list(CONTROLLERS))
    args = ap.parse_args()

    robust = {"lam_alpha_eps": args.lam_alpha_eps, "lam_sigma": args.lam_sigma}
    specs = [dict(controller=c, plant=args.plant, theta0=args.theta0, noise_bound=eps, seed=s, t_end=args.t_end,
                  n_step=args.n_step, robust=robust if c == "ddmpc" else None, dither=args.dither)
             for eps in args.eps for s in range(args.seeds) for c in args.controllers]
    save_rows(run_many(specs, args.workers, args.out), args.out)


if __name__ == "__main__":
    main()
