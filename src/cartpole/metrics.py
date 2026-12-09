"""Closed-loop metrics for one simulated run. Every controller is scored by the same function."""
from __future__ import annotations

import numpy as np

THETA_FAIL = np.pi / 9  # pole angle (20 deg) beyond which a run counts as diverged [rad]
POS_LIMIT = 1.0         # cart excursion [m] beyond which a run counts as drifted (pole up, cart gone)


def run_metrics(
    xs: np.ndarray,
    us: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    dt: float,
    t_start: int = 0,
    u_max: float | None = None,
    failed: bool = False,
    settle_tol: float = 0.02,
    solve_times: list[float] | None = None,
    theta_fail: float = THETA_FAIL,
) -> dict[str, float | bool]:
    """Score one run.

    xs: true states (T+1, n); us: applied inputs (T, m) with len(xs) == len(us) + 1.
    Cost, settling time and saturation are measured from step `t_start` (use the data-driven MPC
    warm-up length n so that every controller is scored on the same window).
    `failed` marks a run that was aborted (solver failure, divergence); such runs get
    NaN for cost and settling time.

    Flags: `diverged` = aborted, non-finite, or peak |theta| > theta_fail. `drifted` = not diverged but
    peak |cart position| > POS_LIMIT (pole stayed up, cart ran away). `ok` = neither.
    """
    if len(xs) != len(us) + 1:
        raise ValueError("Expected len(xs) == len(us) + 1.")
    finite = bool(np.all(np.isfinite(xs)))
    diverged = failed or not finite or (finite and float(np.abs(xs[:, 2]).max()) > theta_fail)

    out: dict[str, float | bool] = {"diverged": bool(diverged)}
    if diverged or len(us) <= t_start:
        out.update(cost=np.nan, settling_time=np.nan, rms_final=np.nan, effort_u2=np.nan,
                   pct_saturated=np.nan)
    else:
        x, u = xs[t_start:-1], np.asarray(us[t_start:]).reshape(len(us) - t_start, -1)
        stage = np.einsum("ti,ij,tj->t", x, Q, x) + np.einsum("ti,ij,tj->t", u, R, u)
        norm = np.linalg.norm(xs[t_start:], axis=1)
        outside = np.flatnonzero(norm > settle_tol * max(norm[0], 1e-12))
        if outside.size == 0:
            settling = 0.0
        elif outside[-1] == len(norm) - 1:
            settling = np.nan  # still outside the band at the end of the run
        else:
            settling = float((outside[-1] + 1) * dt)
        tail = max(int(round(1.0 / dt)), 1)
        out.update(
            cost=float(stage.sum()),
            settling_time=settling,
            rms_final=float(np.sqrt(np.mean(norm[-tail:] ** 2))),
            effort_u2=float(np.sum(u ** 2) * dt),
            pct_saturated=float(100.0 * np.mean(np.abs(u) >= u_max - 1e-9)) if u_max is not None else np.nan,
        )
    with np.errstate(invalid="ignore"):
        out["peak_theta"] = float(np.nanmax(np.abs(xs[:, 2]))) if finite else np.nan
        out["peak_pos"] = float(np.nanmax(np.abs(xs[:, 0]))) if finite else np.nan
    out["drifted"] = bool(not diverged and out["peak_pos"] > POS_LIMIT)
    out["ok"] = bool(not diverged and not out["drifted"])
    if solve_times:
        out["solve_median_ms"] = float(1e3 * np.median(solve_times))
        out["solve_max_ms"] = float(1e3 * np.max(solve_times))
    return out
