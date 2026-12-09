"""Discrete-time infinite-horizon LQR."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are


def dlqr(Ad: np.ndarray, Bd: np.ndarray, Q: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (K, P) with u[k] = -K x[k] and P the solution of the discrete Riccati equation."""
    P = solve_discrete_are(Ad, Bd, Q, R)
    K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K, 0.5 * (P + P.T)