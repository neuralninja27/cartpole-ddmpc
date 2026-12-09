"""Is the ridge weight the cause of the seed-dependent error? Noise-free LTI plant, a few data draws, three weights.

Seeds are the four worst and two best draws of results/seed_diagnostic.csv at noise 0 (chosen after looking at
it, so this is a mechanism check on selected seeds, not a statistical test). Writes results/ridge_check.csv.
"""
from __future__ import annotations

import argparse

from common import run_many, save_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[16, 11, 4, 0, 5, 23])
    ap.add_argument("--lam-alpha-eps", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--dither", type=float, default=3.0)
    ap.add_argument("--t-end", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    specs = [dict(controller="ddmpc", plant="lti", theta0=0.1, noise_bound=0.0, seed=s, t_end=args.t_end, n_step=4,
                  dither=args.dither, robust={"lam_alpha_eps": a, "lam_sigma": 1000.0})
             for s in args.seeds for a in args.lam_alpha_eps]
    path = save_rows(run_many(specs, args.workers, "ridge"), "ridge_check")
    import pandas as pd

    df = pd.read_csv(path)
    for col, label in (("rms_final", "final error"), ("peak_pos", "peak cart position [m]")):
        print(f"\n{label} (rows: seed, columns: lam_alpha_eps)")
        print(df.pivot_table(index="seed", columns="ddmpc_lam_alpha_eps", values=col).round(4).to_string())


if __name__ == "__main__":
    main()