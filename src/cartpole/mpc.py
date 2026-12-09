"""Linear model predictive control for the discretised cart-pole, solved with cvxpy."""
from __future__ import annotations

import time

import cvxpy as cp
import numpy as np

from cartpole.lqr import dlqr


class LinearMPC:
    """Finite-horizon constrained LQ problem, re-solved at every sampling instant.

    minimise   sum_{k=0}^{N-1} (x_k' Q x_k + u_k' R u_k) + x_N' P x_N + slack penalty
    subject to x_0 = measured state, x_{k+1} = Ad x_k + Bd u_k,
               |u_k| <= u_max, |position_k| <= pos_max + slack_k, slack_k >= 0.

    P defaults to the discrete LQR cost-to-go, so with no constraints the
    controller equals discrete LQR. With terminal_equality=True the terminal cost
    is dropped and x_N = 0 is enforced instead (scheme of Berberich et al.). The position limit is soft (exact L1 penalty)
    so the problem stays feasible for any measured state.
    """

    def __init__(
        self,
        Ad: np.ndarray,
        Bd: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        horizon: int,
        u_max: float | None = None,
        pos_max: float | None = None,
        terminal_P: np.ndarray | None = None,
        terminal_equality: bool = False,
        slack_weight: float = 1e3,
        solver: str = cp.CLARABEL,
        **solver_opts,
    ) -> None:
        n, m = Bd.shape
        P = dlqr(Ad, Bd, Q, R)[1] if terminal_P is None else 0.5 * (terminal_P + terminal_P.T)
        Q, R = 0.5 * (Q + Q.T), 0.5 * (R + R.T)

        self._x0 = cp.Parameter(n)
        self._X = cp.Variable((n, horizon + 1))
        self._U = cp.Variable((m, horizon))

        cost = 0 if terminal_equality else cp.quad_form(self._X[:, horizon], P)
        constraints = [self._X[:, 0] == self._x0]
        if terminal_equality:
            constraints.append(self._X[:, horizon] == 0)
        for k in range(horizon):
            cost += cp.quad_form(self._X[:, k], Q) + cp.quad_form(self._U[:, k], R)
            constraints.append(self._X[:, k + 1] == Ad @ self._X[:, k] + Bd @ self._U[:, k])
        if u_max is not None:
            constraints.append(cp.abs(self._U) <= u_max)
        if pos_max is not None:
            slack = cp.Variable(horizon + 1, nonneg=True)
            constraints.append(cp.abs(self._X[0, :]) <= pos_max + slack)
            cost += slack_weight * cp.sum(slack)

        self._problem = cp.Problem(cp.Minimize(cost), constraints)
        self._solver = solver
        self._solver_opts = solver_opts
        self.last_solve_time = 0.0

    def __call__(self, x: np.ndarray) -> float:
        """Return the first input of the optimal sequence for measured state x."""
        self._x0.value = np.asarray(x, dtype=float)
        start = time.perf_counter()
        self._problem.solve(solver=self._solver, **self._solver_opts)
        self.last_solve_time = time.perf_counter() - start
        if self._problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"MPC solve failed: {self._problem.status}")
        return float(self._U.value[0, 0])