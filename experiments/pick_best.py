"""Pick the tuned robust-scheme settings from results/tuning.csv and print "<lam_alpha_eps> <dither>".

Ranking per (lam_alpha_eps, dither) setting: fewest failed runs first (diverged or drifted, i.e. not `ok`),
then lowest median final RMS error (a failed run counts as infinite error). The tuning seeds (100..) are
disjoint from the evaluation seeds (0..), see tune_ddmpc.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from common import RESULTS


def main() -> None:
    df = pd.read_csv(RESULTS / "tuning.csv")
    df["failed"] = df.diverged.astype(bool) | df.drifted.astype(bool)
    df["rms"] = np.where(df.failed, np.inf, df.rms_final.fillna(np.inf))
    g = df.groupby(["ddmpc_lam_alpha_eps", "dither"]).agg(failed=("failed", "sum"), median_rms=("rms", "median"))
    best = g.sort_values(["failed", "median_rms"]).index[0]
    print(f"{best[0]:g} {best[1]:g}")
    print(g.sort_values(["failed", "median_rms"]).to_string(), file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
