"""Build all figures from results/*.csv. Never simulates: re-run the experiment scripts to refresh data.

Output: results/fig_*.png. Figures whose CSV is missing are skipped.
Colours: a baseline grey plus three palette hues; line style and marker also differ per controller
so identity never relies on colour alone.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import RESULTS

from cartpole.metrics import POS_LIMIT

STYLE = {  # colour, linestyle, marker, label
    "lqr": ("#5a5a5a", "-", "o", "LQR"),
    "mpc_lqr": ("#f47230", ":", "s", "MPC (LQR terminal cost)"),
    "mpc_te": ("#257de0", "-", "^", "MPC (terminal equality)"),
    "ddmpc": ("#ee7fac", "--", "D", "Data-driven MPC (data only)"),
}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "figure.dpi": 120})


def _load(name: str) -> pd.DataFrame | None:
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "diverged" in df:  # result tables only (not trajectories)
        if "drifted" not in df:  # CSV written before the drift flag existed
            df["drifted"] = ~df.diverged.astype(bool) & (df.peak_pos > POS_LIMIT)
        df["ok"] = ~df.diverged.astype(bool) & ~df.drifted.astype(bool)
    return df


def fig_tier1() -> None:
    traj = _load("tier1_traj")
    if traj is None:
        return
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7), sharex=True)
    for c, (col, ls, _, label) in STYLE.items():
        d = traj[traj.controller == c]
        lw = 2.4 if c == "ddmpc" else 1.6
        for ax, y in zip(axes, ("x2", "x0", "u")):
            ax.plot(d.t, d[y], color=col, ls=ls, lw=lw, label=label)
    axes[0].set_ylabel("pole angle [rad]")
    axes[1].set_ylabel("cart position [m]")
    axes[2].set_ylabel("force [N]")
    axes[2].set_xlabel("time [s]")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Tier 1: noise-free linearised cart-pole (data-driven MPC and MPC-TE overlap exactly)")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_tier1_trajectories.png")
    plt.close(fig)
    checks = RESULTS / "tier1_checks.json"
    if checks.exists():
        print(json.dumps(json.loads(checks.read_text()), indent=2))


def fig_noise(name: str = "noise", title: str = "nonlinear plant") -> None:
    df = _load(name)
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c, (col, ls, mk, label) in STYLE.items():
        d = df[df.controller == c]
        rate = d.groupby("noise_bound").ok.mean() * 100
        axes[0].plot(rate.index, rate.values, color=col, ls=ls, marker=mk, label=label)
    axes[0].set_xticks(sorted(df.noise_bound.unique()))
    axes[0].set_xlabel("noise bound eps_bar")
    axes[0].set_ylabel("success rate [%]")
    axes[0].set_ylim(-5, 105)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title(f"{title}: success over {int(df.seed.nunique())} seeds\n(pole up AND |x| < {POS_LIMIT:g} m)", fontsize=10)

    # Every run is drawn (no hidden outliers): dots = ok, red crosses = drifted. Diverged runs have no RMS.
    eps = sorted(df.noise_bound.unique())
    width = 0.8 / len(STYLE)
    rng = np.random.default_rng(0)
    for k, (c, (col, _, _, label)) in enumerate(STYLE.items()):
        for i, e in enumerate(eps):
            d = df[(df.controller == c) & (df.noise_bound == e) & ~df.diverged.astype(bool)].dropna(subset=["rms_final"])
            if d.empty:
                continue
            x = i + (k - (len(STYLE) - 1) / 2) * width + rng.uniform(-0.3, 0.3, len(d)) * width
            good, bad = d.ok.values, ~d.ok.values
            axes[1].scatter(x[good], d.rms_final.values[good], s=14, color=col, alpha=0.8, zorder=3)
            axes[1].scatter(x[bad], d.rms_final.values[bad], s=40, marker="x", color="#b3261e", zorder=4)
            axes[1].hlines(d.rms_final.median(), i + (k - 0.5 - (len(STYLE) - 1) / 2) * width,
                           i + (k + 0.5 - (len(STYLE) - 1) / 2) * width, color="black", lw=1.2, zorder=5)
    for c, (col, _, mk, label) in STYLE.items():
        axes[1].scatter([], [], s=14, color=col, label=label)
    axes[1].scatter([], [], s=40, marker="x", color="#b3261e", label="drifted run")
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].set_xticks(range(len(eps)), [f"{e:g}" for e in eps])
    axes[1].set_xlabel("noise bound eps_bar")
    axes[1].set_ylabel("RMS ||x|| over last 1 s (one dot per run)")
    axes[1].set_yscale("log")
    axes[1].set_title("Steady-state error, all runs (black bar = median)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / f"fig_{name}.png")
    plt.close(fig)


def fig_timing() -> None:
    df = _load("timing")
    if df is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, sweep, xl in zip(axes, ("N", "L"), ("data length N", "prediction length L")):
        for c in ("ddmpc", "mpc_te"):
            d = df[(df["sweep"] == sweep) & (df.controller == c)].sort_values("value")
            col, ls, mk, label = STYLE[c]
            ax.plot(d.value, d.median_ms, color=col, ls=ls, marker=mk, label=label)
        ax.set_xlabel(xl)
        ax.set_yscale("log")
    axes[0].set_ylabel("median solve time per step [ms]")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Computation: median solve time per step vs data length N and prediction length L")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_timing.png")
    plt.close(fig)


def fig_tuning() -> None:
    df = _load("tuning")
    if df is None:
        return
    piv = df.pivot_table(index="dither", columns="ddmpc_lam_alpha_eps", values="ok", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(1.1 * piv.shape[1] + 2.5, 0.8 * piv.shape[0] + 1.8))
    im = ax.imshow(piv.values, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [f"{i:g}" for i in piv.index])
    for (i, j), v in np.ndenumerate(piv.values):
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 60 else "black")
    ax.set_xlabel("lam_alpha_eps (ridge weight on alpha)")
    ax.set_ylabel("data dither amplitude [N]")
    ax.set_title("Robust data-driven MPC tuning: success rate over seeds")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="success [%]")
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_tuning.png")
    plt.close(fig)


def main() -> None:
    for f in (fig_tier1, fig_noise, fig_timing, fig_tuning):
        f()
    fig_noise("noise_lti", "linearised plant (control)")
    print("figures in", RESULTS)


if __name__ == "__main__":
    main()
