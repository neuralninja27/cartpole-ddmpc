"""Does the data draw explain the failures? Final error of the robust data-driven MPC vs data-matrix features.

For each seed the data experiment (and the measurement noise) changes. We run the closed loop on the chosen plant
and relate the final RMS error to features of the recorded data:
  * s_min:      smallest non-negligible singular value of the stacked Hankel matrix [H_u; H_y] (depth L + n),
  * cond:       s_max / s_min of the same matrix,
  * pe_strength: smallest singular value of H_u of depth L + 2n divided by sqrt(#columns) (excitation strength).
Writes results/seed_diagnostic.csv and prints Spearman rank correlations (feature vs log final error).
The correlation is exploratory evidence about a hypothesis, not a proof of mechanism.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from common import L, N_DATA, N_STATES, RESULTS, ROBUST_DEFAULT, collect_experiment, run_many, save_rows
from scipy.stats import spearmanr

from cartpole.data_driven_mpc import hankel


def data_features(u_d: np.ndarray, y_d: np.ndarray) -> dict[str, float]:
    s = np.linalg.svd(np.vstack([hankel(u_d, L + N_STATES), hankel(y_d, L + N_STATES)]), compute_uv=False)
    rank = int(np.sum(s > s[0] * max(5 * (L + N_STATES), len(u_d)) * np.finfo(float).eps))
    h_u = hankel(u_d, L + 2 * N_STATES)
    pe = np.linalg.svd(h_u, compute_uv=False)[-1] / np.sqrt(h_u.shape[1])
    return {"rank": rank, "s_min": float(s[rank - 1]), "cond": float(s[0] / s[rank - 1]), "pe_strength": float(pe)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", choices=("nl", "lti"), default="lti")
    ap.add_argument("--eps", type=float, nargs="+", default=[0.0, 0.005])
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--theta0", type=float, default=0.1)
    ap.add_argument("--t-end", type=float, default=8.0)
    ap.add_argument("--n-step", type=int, default=4)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lam-alpha-eps", type=float, default=ROBUST_DEFAULT["lam_alpha_eps"])
    ap.add_argument("--lam-sigma", type=float, default=ROBUST_DEFAULT["lam_sigma"])
    ap.add_argument("--dither", type=float, default=1.0)
    args = ap.parse_args()

    robust = {"lam_alpha_eps": args.lam_alpha_eps, "lam_sigma": args.lam_sigma}
    specs = [dict(controller="ddmpc", plant=args.plant, theta0=args.theta0, noise_bound=e, seed=s,
                  t_end=args.t_end, n_step=args.n_step, robust=robust, dither=args.dither)
             for e in args.eps for s in range(args.seeds)]
    rows = run_many(specs, args.workers, "seed-diag")
    for r in rows:
        u_d, y_d = collect_experiment(args.plant, r["noise_bound"], r["seed"], N_DATA, args.dither)
        r.update(data_features(u_d, y_d))
    save_rows(rows, "seed_diagnostic")

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("traj", "costs")} for r in rows])
    df["ok"] = df.ok.astype(bool)
    print(f"\nSpearman correlation with log10(final RMS error), plant={args.plant}, {args.seeds} seeds per noise level")
    for e, g in df.groupby("noise_bound"):
        g = g.dropna(subset=["rms_final"])
        line = ", ".join(f"{f}: {spearmanr(g[f], np.log10(g.rms_final)).statistic:+.2f}" for f in ("s_min", "cond", "pe_strength"))
        print(f"  noise {e:g}  (n={len(g)}, failed={int((~g.ok).sum())})  {line}")
    RESULTS.mkdir(exist_ok=True)


if __name__ == "__main__":
    main()
