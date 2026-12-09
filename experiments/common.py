"""Shared configuration, controller factories and the single-trial runner used by every experiment.

Fairness rules enforced here:
  * same Q, R, input limit, sampling time and prediction length for all controllers,
  * every controller applies u = 0 for the first N_STATES steps (the data-driven MPC needs n samples of history),
  * every controller receives the same measurement sequence (same noise seed, y = x + noise),
  * cost / settling are scored from step N_STATES on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cvxpy as cp
import numpy as np

from cartpole.data_driven_mpc import DataDrivenMPC, DataDrivenMPCController, collect_data, with_warmup
from cartpole.lqr import dlqr
from cartpole.metrics import THETA_FAIL, run_metrics
from cartpole.mpc import LinearMPC
from cartpole.plant import DT, N_STATES, CartPoleParams, discretise, linearise, rk4_step

RESULTS = Path(__file__).resolve().parent.parent / "results"

U_MAX = 15.0                                   # input limit [N]
Q = np.diag([1.0, 1.0, 10.0, 1.0])
R = np.array([[0.1]])
L = 75                                         # prediction length; MPC horizon is L - N_STATES
N_DATA = 400                                   # samples in the data experiment
DITHER = 1.0                                   # data-experiment dither amplitude [N]
CONTROLLERS = ("lqr", "mpc_te", "mpc_lqr", "ddmpc")
# Starting point for the robust scheme on the nonlinear plant. NOT validated: run tune_ddmpc.py.
ROBUST_DEFAULT = {"lam_alpha_eps": 1.0, "lam_sigma": 1000.0}


@dataclass
class System:
    params: CartPoleParams
    Ad: np.ndarray
    Bd: np.ndarray
    K: np.ndarray


@lru_cache(maxsize=1)
def get_system() -> System:
    params = CartPoleParams()
    Ad, Bd = discretise(*linearise(params), DT)
    K, _ = dlqr(Ad, Bd, Q, R)
    return System(params, Ad, Bd, K)


def plant_step(kind: str) -> Callable[[np.ndarray, float], np.ndarray]:
    """Return x[k+1] = f(x[k], u[k]) for the 'lti' (linearised) or 'nl' (nonlinear) plant."""
    s = get_system()
    if kind == "lti":
        return lambda x, u: s.Ad @ x + s.Bd[:, 0] * u
    if kind == "nl":
        return lambda x, u: rk4_step(x, u, s.params, DT)
    raise ValueError(f"Unknown plant '{kind}'.")


class Timed:
    """Wrap a callable and record the wall time of each call."""

    def __init__(self, fn: Callable) -> None:
        self.fn, self.times = fn, []

    def __call__(self, *args):
        t0 = time.perf_counter()
        out = self.fn(*args)
        self.times.append(time.perf_counter() - t0)
        return out


@dataclass
class Ctrl:
    name: str
    fn: Callable[[np.ndarray], float]
    solve_times: list = field(default_factory=list)
    ddmpc: DataDrivenMPCController | None = None


def collect_experiment(plant: str, noise_bound: float, seed: int, n_data: int = N_DATA, dither: float = DITHER):
    """Record the data experiment for `seed` (stabilising LQR gain + uniform dither, bounded output noise)."""
    s = get_system()
    step = plant_step(plant)
    rng = np.random.default_rng(seed + 1_000)
    u_d, y_d, _ = collect_data(lambda x, u: step(x, float(u[0])), s.K, n_data, dither,
                               noise_bound=noise_bound, u_max=U_MAX, rng=rng)
    return u_d, y_d


def build_controller(name: str, plant: str, noise_bound: float, seed: int, *, L_: int = L,
                     n_data: int = N_DATA, dither: float = DITHER, n_step: int = 1,
                     robust: dict | None = None) -> Ctrl:
    """Build one controller. The data-driven MPC collects its own data from `plant` (stabilised by the LQR gain + dither)."""
    s = get_system()
    n = N_STATES
    if name == "lqr":
        inner = Timed(lambda y: float(-(s.K @ y).item()))
        return Ctrl(name, with_warmup(inner, n), inner.times)
    if name in ("mpc_te", "mpc_lqr"):
        mpc = LinearMPC(s.Ad, s.Bd, Q, R, horizon=L_ - n, u_max=U_MAX, terminal_equality=(name == "mpc_te"))
        inner = Timed(mpc)
        return Ctrl(name, with_warmup(inner, n), inner.times)
    if name == "ddmpc":
        u_d, y_d = collect_experiment(plant, noise_bound, seed, n_data, dither)
        kw = {} if robust is None else dict(robust)
        dp = DataDrivenMPC(u_d, y_d, n, L_, Q, R, u_bounds=(-U_MAX, U_MAX), **kw)
        times: list = []
        raw_solve = dp.solve

        def timed_solve(u_ini, y_ini):
            t0 = time.perf_counter()
            out = raw_solve(u_ini, y_ini)
            times.append(time.perf_counter() - t0)
            return out

        dp.solve = timed_solve  # type: ignore[method-assign]
        c = DataDrivenMPCController(dp, n_step=n_step, u_max=U_MAX, eps_bar=noise_bound)
        return Ctrl(name, c, times, ddmpc=c)
    raise ValueError(f"Unknown controller '{name}'.")


def simulate_plant(controller: Callable[[np.ndarray], float], x0: np.ndarray, plant: str, t_end: float,
                   noise_bound: float = 0.0, seed: int = 0, theta_fail: float = THETA_FAIL):
    """Closed loop on the chosen plant. Returns (xs (T+1, n), us (T,), failed).

    The run stops early (failed=True) on a solver error, a non-finite state, or |theta| > theta_fail (default THETA_FAIL).
    The controller sees the state plus uniform noise in [-noise_bound, noise_bound]; the noise
    sequence depends only on `seed`, so all controllers see the same noise.
    """
    step = plant_step(plant)
    rng = np.random.default_rng(seed + 10_000)
    x = np.asarray(x0, dtype=float).copy()
    xs, us, failed = [x.copy()], [], False
    for _ in range(int(round(t_end / DT))):
        noise = rng.uniform(-noise_bound, noise_bound, N_STATES) if noise_bound > 0 else 0.0
        try:
            u = float(np.clip(controller(x + noise), -U_MAX, U_MAX))
        except (RuntimeError, cp.error.SolverError):  # infeasible / numerically failed QP
            failed = True
            break
        x = step(x, u)
        xs.append(x.copy())
        us.append(u)
        if not np.all(np.isfinite(x)) or abs(x[2]) > theta_fail:
            failed = True
            break
    return np.array(xs), np.array(us), failed


def run_trial(spec: dict) -> dict:
    """Run one (controller, plant, theta0, noise, seed) trial and return a flat result row.

    Module-level so it can be sent to a ProcessPoolExecutor. spec keys: controller, plant, theta0,
    noise_bound, seed, t_end, plus optional n_step, robust, L, n_data, dither, theta_fail, return_traj.
    """
    row = {k: v for k, v in spec.items() if k not in ("return_traj", "robust")}
    if spec.get("robust"):
        row.update({f"ddmpc_{k}": v for k, v in spec["robust"].items()})
    try:
        ctrl = build_controller(spec["controller"], spec["plant"], spec["noise_bound"], spec["seed"],
                                L_=spec.get("L", L), n_data=spec.get("n_data", N_DATA),
                                dither=spec.get("dither", DITHER), n_step=spec.get("n_step", 1),
                                robust=spec.get("robust"))
    except ValueError as e:  # e.g. data not persistently exciting
        row.update(diverged=True, drifted=False, ok=False, error=str(e)[:80])
        return row
    x0 = np.array([0.0, 0.0, spec["theta0"], 0.0])
    theta_fail = spec.get("theta_fail", THETA_FAIL)
    xs, us, failed = simulate_plant(ctrl.fn, x0, spec["plant"], spec["t_end"], spec["noise_bound"], spec["seed"],
                                    theta_fail)
    row.update(run_metrics(xs, us, Q, R, DT, t_start=N_STATES, u_max=U_MAX, failed=failed,
                           solve_times=ctrl.solve_times or None, theta_fail=theta_fail))
    if ctrl.ddmpc is not None:
        row["costs"] = list(ctrl.ddmpc.costs)
        margins = ctrl.ddmpc.slack_margins
        if margins:  # margin of the dropped constraint (6d) relative to the noise bound; > 0 means violated
            row["slack_margin_max"] = float(np.max(margins))
            row["slack_viol_frac"] = float(np.mean(np.asarray(margins) > 0))
    if spec.get("return_traj"):
        row["traj"] = (xs, us)
    return row


def run_many(specs: list[dict], workers: int = 1, label: str = "") -> list[dict]:
    """Run trials sequentially or in a process pool, printing progress."""
    rows: list[dict] = []
    if workers <= 1:
        for i, sp in enumerate(specs, 1):
            rows.append(run_trial(sp))
            print(f"[{label}] {i}/{len(specs)} {sp['controller']} diverged={rows[-1]['diverged']}", flush=True)
        return rows
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_trial, sp): i for i, sp in enumerate(specs)}
        results: dict[int, dict] = {}
        for k, f in enumerate(as_completed(futures), 1):
            results[futures[f]] = f.result()
            print(f"[{label}] {k}/{len(specs)} done", flush=True)
    return [results[i] for i in range(len(specs))]


def save_rows(rows: list[dict], name: str) -> Path:
    """Write result rows (without trajectories) to results/<name>.csv."""
    import pandas as pd

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("traj", "costs")} for r in rows])
    path = RESULTS / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    return path
