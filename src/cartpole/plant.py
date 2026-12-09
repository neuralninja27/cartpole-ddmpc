"""Cart-pole plant: nonlinear dynamics, linearisation, discretisation, simulation.

State x = [cart position, cart velocity, pole angle from upright, pole angular velocity].
Input u = horizontal force on the cart [N]. Friction is neglected.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.signal import cont2discrete

N_STATES = 4
DT = 0.02  # sampling period [s]; keep identical for plant, MPC and data-driven MPC


@dataclass(frozen=True)
class CartPoleParams:
    cart_mass: float = 1.0    # M [kg]
    pole_mass: float = 0.1    # m [kg]
    pole_length: float = 0.5  # L, pivot to pole centre of mass [m]
    gravity: float = 9.81     # g [m/s^2]


def dynamics(x: np.ndarray, u: float, p: CartPoleParams) -> np.ndarray:
    """Continuous-time nonlinear dynamics, returns dx/dt."""
    _, v, theta, omega = x
    s, c = np.sin(theta), np.cos(theta)
    M, m, L, g = p.cart_mass, p.pole_mass, p.pole_length, p.gravity
    cart_acc = (u + m * L * omega**2 * s - m * g * s * c) / (M + m * s**2)
    pole_acc = (g * s - cart_acc * c) / L
    return np.array([v, cart_acc, omega, pole_acc])


def linearise(p: CartPoleParams) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time linear model dx/dt = A x + B u about the upright equilibrium."""
    M, m, L, g = p.cart_mass, p.pole_mass, p.pole_length, p.gravity
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -m * g / M, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, (M + m) * g / (M * L), 0.0],
    ])
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * L)]])
    return A, B


def discretise(A: np.ndarray, B: np.ndarray, dt: float = DT) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-order-hold discretisation: x[k+1] = Ad x[k] + Bd u[k]."""
    Ad, Bd, *_ = cont2discrete((A, B, np.eye(A.shape[0]), np.zeros((A.shape[0], B.shape[1]))), dt, method="zoh")
    return Ad, Bd


def rk4_step(x: np.ndarray, u: float, p: CartPoleParams, dt: float = DT) -> np.ndarray:
    """One classical Runge-Kutta step with the input held constant over dt."""
    k1 = dynamics(x, u, p)
    k2 = dynamics(x + 0.5 * dt * k1, u, p)
    k3 = dynamics(x + 0.5 * dt * k2, u, p)
    k4 = dynamics(x + dt * k3, u, p)
    return x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate(
    controller: Callable[[np.ndarray], float],
    x0: np.ndarray,
    p: CartPoleParams,
    t_end: float = 5.0,
    dt: float = DT,
    u_max: float = np.inf,
    noise_bound: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-loop simulation on the nonlinear plant.

    The controller sees the measured state (true state plus noise drawn uniformly
    from [-noise_bound, noise_bound] on every component, matching the bounded-noise
    assumption of Berberich et al.). Its output is saturated
    at +/- u_max before it reaches the plant.

    Returns (t, xs, us): times (n+1,), states (n+1, 4), applied inputs (n,).
    """
    if noise_bound > 0.0 and rng is None:
        rng = np.random.default_rng()
    n_steps = int(round(t_end / dt))
    x = np.asarray(x0, dtype=float).copy()
    xs, us = [x.copy()], []
    for _ in range(n_steps):
        x_meas = x + rng.uniform(-noise_bound, noise_bound, N_STATES) if noise_bound > 0.0 else x
        u = float(np.clip(controller(x_meas), -u_max, u_max))
        x = rk4_step(x, u, p, dt)
        xs.append(x.copy())
        us.append(u)
    return np.arange(n_steps + 1) * dt, np.array(xs), np.array(us)