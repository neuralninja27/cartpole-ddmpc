"""Sanity checks. Run with: pytest -q"""
import numpy as np

from cartpole.lqr import dlqr
from cartpole.mpc import LinearMPC
from cartpole.plant import CartPoleParams, DT, discretise, linearise, simulate

PARAMS = CartPoleParams()
Q = np.diag([1.0, 1.0, 10.0, 1.0])
R = np.array([[0.1]])


def _model():
    return discretise(*linearise(PARAMS), DT)


def test_discretisation_matches_matrix_exponential():
    A, _ = linearise(PARAMS)
    Ad, _ = _model()
    expected = np.sort_complex(np.exp(np.linalg.eigvals(A) * DT))
    assert np.allclose(np.sort_complex(np.linalg.eigvals(Ad)), expected, atol=1e-6)


def test_unconstrained_mpc_equals_lqr():
    Ad, Bd = _model()
    K, _ = dlqr(Ad, Bd, Q, R)
    mpc = LinearMPC(Ad, Bd, Q, R, horizon=20)
    rng = np.random.default_rng(0)
    for _ in range(10):
        x = rng.uniform(-0.2, 0.2, size=4)
        assert abs(mpc(x) - (-K @ x).item()) < 1e-4


def test_constrained_mpc_respects_input_limit_and_stabilises():
    Ad, Bd = _model()
    mpc = LinearMPC(Ad, Bd, Q, R, horizon=40, u_max=10.0)
    _, xs, us = simulate(mpc, np.array([0.0, 0.0, 0.25, 0.0]), PARAMS, t_end=5.0, u_max=10.0)
    assert np.max(np.abs(us)) <= 10.0 + 1e-9
    assert np.linalg.norm(xs[-1]) < 0.05