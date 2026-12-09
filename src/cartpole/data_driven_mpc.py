"""Data-driven MPC for regulation to the origin.

The prediction model is not a state-space model but the set of trajectories spanned by block-Hankel
matrices of one recorded input-output experiment (Willems' fundamental lemma).

Implements Berberich, Koehler, Mueller, Allgoewer, "Data-Driven Model Predictive Control with
Stability and Robustness Guarantees" (IEEE TAC, 2021): nominal scheme (eq. 3) and robust scheme
(eq. 6, without the non-convex constraint (6d), which is checked a posteriori by `slack_margin`).

Differences from the earlier Hankel-matrix predictive controller of Coulson et al. (2019), from which
the idea of predicting directly from data originates: terminal equality constraint on the last n
predicted samples, quadratic (not l1) regularisation, the last n samples as initial condition and an
optional n-step application. These are the ingredients of the stability proofs.

Output convention: y = C x + D u. For the cart-pole we use y = x (C = I, D = 0).
The predicted trajectory has length L + n: the first n samples are the measured
past (initial condition), the last L samples are the prediction. The last n
predicted samples are forced to zero (terminal equality constraint).
"""
from __future__ import annotations

from collections import deque
from typing import Callable

import cvxpy as cp
import numpy as np
from scipy.linalg import eigh


def hankel(w: np.ndarray, depth: int) -> np.ndarray:
    """Block-Hankel matrix of w (T x dim); column j stacks w[j], ..., w[j + depth - 1]."""
    n_cols = w.shape[0] - depth + 1
    if n_cols < 1:
        raise ValueError("Signal shorter than Hankel depth.")
    return np.stack([w[j:j + depth].ravel() for j in range(n_cols)], axis=1)


def _psd_sqrt(M: np.ndarray) -> np.ndarray:
    """Symmetric square root S of a PSD matrix, S @ S = M."""
    w, V = eigh(0.5 * (M + M.T))
    return (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T


def collect_data(
    step: Callable[[np.ndarray, np.ndarray], np.ndarray],
    K: np.ndarray,
    n_samples: int,
    dither_bound: float,
    noise_bound: float = 0.0,
    u_max: float = np.inf,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Record one experiment on an open-loop unstable plant (y = x).

    The plant is stabilised by u = -K x + v with v ~ U[-dither_bound, dither_bound].
    Any recorded (u, y) is a valid trajectory of the plant; persistency of
    excitation must still be checked (DataDrivenMPC does this).

    Returns (u_d, y_d, x_d): applied inputs (N, m), noisy outputs (N, n), true states (N, n).
    Noise is uniform in [-noise_bound, noise_bound], i.e. bounded as assumed by Berberich et al.
    """
    rng = np.random.default_rng() if rng is None else rng
    m, n = K.shape
    x = np.zeros(n)
    us, ys, xs = [], [], []
    for _ in range(n_samples):
        u = -K @ x + rng.uniform(-dither_bound, dither_bound, m)
        if np.any(np.abs(u) > u_max):
            raise ValueError("Data experiment hit the input limit; reduce dither_bound.")
        us.append(u)
        xs.append(x)
        ys.append(x + rng.uniform(-noise_bound, noise_bound, n))
        x = step(x, u)
    return np.array(us), np.array(ys), np.array(xs)


class DataDrivenMPC:
    """Receding-horizon QP over alpha (and slack sigma in the robust case).

    lam_sigma=None  -> nominal scheme (eq. 3): needs L >= n, noise-free data.
    lam_sigma=float -> robust scheme (eq. 6): needs L >= 2n; cost adds
                       lam_alpha_eps * ||alpha||^2 + lam_sigma * ||sigma||^2
                       (lam_alpha_eps is the product lambda_alpha * eps_bar).
    """

    def __init__(
        self,
        u_d: np.ndarray,
        y_d: np.ndarray,
        n: int,
        L: int,
        Q: np.ndarray,
        R: np.ndarray,
        u_bounds: tuple[float, float] | None = None,
        lam_alpha_eps: float = 0.0,
        lam_sigma: float | None = None,
    ) -> None:
        robust = lam_sigma is not None
        if L < (2 * n if robust else n):
            raise ValueError("Horizon too short: need L >= n (nominal) or L >= 2n (robust).")
        m, p = u_d.shape[1], y_d.shape[1]
        pe_order = L + 2 * n
        pe_rank = np.linalg.matrix_rank(hankel(u_d, pe_order))
        if pe_rank < m * pe_order:
            raise ValueError(f"Input not persistently exciting of order {pe_order}: "
                             f"rank {pe_rank} < {m * pe_order}. Collect more data / more dither.")

        self.n, self.L, self.m, self.p = n, L, m, p
        self.is_robust = robust
        H_u, H_y = hankel(u_d, L + n), hankel(y_d, L + n)

        # The stacked Hankel matrix has far more columns than its rank (noise-free: n + m(L+n)),
        # so alpha is non-unique and the QP is degenerate. Reparametrise alpha = V beta with V an
        # orthonormal basis of the row space: same feasible (u, y), same ||alpha||_2, full-rank QP.
        stacked = np.vstack([H_u, H_y])
        _, s, Vt = np.linalg.svd(stacked, full_matrices=False)
        rank = int(np.sum(s > s[0] * max(stacked.shape) * np.finfo(float).eps))
        self._V = Vt[:rank].T
        H_u, H_y = H_u @ self._V, H_y @ self._V

        self._alpha = cp.Variable(rank)  # coordinates beta of alpha in the basis V
        self._sigma = cp.Variable(p * (L + n)) if robust else None
        u = H_u @ self._alpha
        y = H_y @ self._alpha - (self._sigma if robust else 0)

        self._u_ini = cp.Parameter(n * m)
        self._y_ini = cp.Parameter(n * p)
        u_f, y_f = u[n * m:], y[n * p:]

        constraints = [
            u[:n * m] == self._u_ini,
            y[:n * p] == self._y_ini,
            u[-n * m:] == 0,
            y[-n * p:] == 0,
        ]
        if u_bounds is not None:
            constraints += [u_f >= u_bounds[0], u_f <= u_bounds[1]]

        sqrt_Q, sqrt_R = _psd_sqrt(Q), _psd_sqrt(R)
        stage_y = cp.sum_squares(cp.reshape(y_f, (L, p), order="C") @ sqrt_Q)
        stage_u = cp.sum_squares(cp.reshape(u_f, (L, m), order="C") @ sqrt_R)
        self._stage = stage_y + stage_u
        cost = self._stage
        if robust:
            cost = cost + lam_alpha_eps * cp.sum_squares(self._alpha) + lam_sigma * cp.sum_squares(self._sigma)

        self._u_f = u_f
        self._problem = cp.Problem(cp.Minimize(cost), constraints)

    def solve(self, u_ini: np.ndarray, y_ini: np.ndarray) -> tuple[np.ndarray, float]:
        """u_ini (n, m), y_ini (n, p): last n measured samples, oldest first.

        Returns (u_opt (L, m), optimal stage cost). For the nominal scheme the
        stage cost equals J*_L of eq. (3).
        """
        self._u_ini.value = np.asarray(u_ini, dtype=float).ravel()
        self._y_ini.value = np.asarray(y_ini, dtype=float).ravel()
        self._problem.solve(solver=cp.CLARABEL)
        if self._problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Data-driven MPC QP failed: {self._problem.status}")
        return self._u_f.value.reshape(self.L, self.m), float(self._stage.value)

    def slack_margin(self, eps_bar: float) -> float:
        """Max over k of ||sigma_k||_inf - eps_bar (1 + ||alpha||_1) for the last solve.

        <= 0 means the dropped constraint (6d) holds. Robust scheme only.
        """
        if self._sigma is None:
            raise ValueError("Nominal scheme has no slack variable.")
        sigma = self._sigma.value.reshape(self.L + self.n, self.p)
        alpha = self._V @ self._alpha.value
        return float(np.max(np.abs(sigma)) - eps_bar * (1.0 + np.sum(np.abs(alpha))))


class DataDrivenMPCController:
    """Stateful single-input controller: measurement y_t -> input u_t.

    Keeps rolling buffers of the last n inputs/outputs. During the first n
    steps no history exists, so it applies u = 0 (wrap LQR/MPC with
    `with_warmup` for an identical start). Re-solves every `n_step` steps and
    applies the first `n_step` inputs open loop (Algorithm 2 uses n_step = n).
    The solve at time t uses samples up to t-1 only, as in the paper.
    """

    def __init__(self, mpc: DataDrivenMPC, n_step: int = 1, u_max: float = np.inf,
                 eps_bar: float | None = None) -> None:
        if mpc.m != 1:
            raise ValueError("DataDrivenMPCController supports single-input systems only.")
        if not 1 <= n_step <= mpc.L:
            raise ValueError("n_step must be in [1, L].")
        self._dp, self._n_step, self._u_max = mpc, n_step, u_max
        self._u_hist: deque = deque(maxlen=mpc.n)
        self._y_hist: deque = deque(maxlen=mpc.n)
        self._queue: deque = deque()
        self.costs: list[float] = []
        # Robust scheme only: margin of the dropped constraint (6d) at every solve, relative to `eps_bar`.
        self._eps_bar = eps_bar
        self.slack_margins: list[float] = []

    def __call__(self, y: np.ndarray) -> float:
        if len(self._u_hist) < self._dp.n:
            u = 0.0
        else:
            if not self._queue:
                u_opt, cost = self._dp.solve(np.array(self._u_hist), np.array(self._y_hist))
                self._queue.extend(u_opt[: self._n_step, 0])
                self.costs.append(cost)
                if self._eps_bar is not None and self._dp.is_robust:
                    self.slack_margins.append(self._dp.slack_margin(self._eps_bar))
            u = float(np.clip(self._queue.popleft(), -self._u_max, self._u_max))
        self._u_hist.append(np.array([u]))
        self._y_hist.append(np.array(y, dtype=float))
        return u


def with_warmup(controller: Callable[[np.ndarray], float], steps: int) -> Callable[[np.ndarray], float]:
    """Apply u = 0 for the first `steps` calls, then delegate (aligns LQR/MPC with the data-driven MPC's start)."""
    count = 0

    def wrapped(y: np.ndarray) -> float:
        nonlocal count
        if count < steps:
            count += 1
            return 0.0
        return controller(y)

    return wrapped
