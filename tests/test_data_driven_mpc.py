"""Data-driven MPC sanity checks on the noise-free linearised cart-pole. Run with: pytest -q

These replace the earlier test_equivalence.py / test_data_controller.py scripts.
"""
import numpy as np
import pytest

from cartpole.data_driven_mpc import DataDrivenMPC, DataDrivenMPCController, collect_data, hankel, with_warmup
from cartpole.lqr import dlqr
from cartpole.mpc import LinearMPC
from cartpole.plant import DT, CartPoleParams, discretise, linearise

U_MAX = 15.0
Q, R = np.diag([1.0, 1.0, 10.0, 1.0]), np.array([[0.1]])
N_STATES, L, N_DATA, STEPS = 4, 75, 400, 150
X0 = np.array([0.0, 0.0, 0.1, 0.0])


@pytest.fixture(scope="module")
def model():
    Ad, Bd = discretise(*linearise(CartPoleParams()), DT)
    return Ad, Bd, dlqr(Ad, Bd, Q, R)[0]


def _simulate(controller, Ad, Bd):
    x, xs, us = X0.copy(), [X0.copy()], []
    for _ in range(STEPS):
        u = float(np.clip(controller(x), -U_MAX, U_MAX))
        x = Ad @ x + Bd[:, 0] * u
        xs.append(x.copy())
        us.append(u)
    return np.array(xs), np.array(us)


def _mpc_te(Ad, Bd):
    return with_warmup(LinearMPC(Ad, Bd, Q, R, horizon=L - N_STATES, u_max=U_MAX, terminal_equality=True), N_STATES)


def _ddmpc(Ad, Bd, K, seed=0):
    u_d, y_d, _ = collect_data(lambda x, u: Ad @ x + Bd @ u, K, N_DATA, 1.0, u_max=U_MAX,
                               rng=np.random.default_rng(seed))
    mpc = DataDrivenMPC(u_d, y_d, N_STATES, L, Q, R, u_bounds=(-U_MAX, U_MAX))
    return DataDrivenMPCController(mpc, u_max=U_MAX)


def test_hankel_layout():
    w = np.arange(12).reshape(6, 2)
    H = hankel(w, 3)
    assert H.shape == (6, 4)
    assert np.array_equal(H[:, 1], w[1:4].ravel())


def test_ddmpc_equals_mpc_with_terminal_equality(model):
    Ad, Bd, K = model
    xs_d, us_d = _simulate(_ddmpc(Ad, Bd, K), Ad, Bd)
    xs_m, us_m = _simulate(_mpc_te(Ad, Bd), Ad, Bd)
    assert np.max(np.abs(us_d - us_m)) < 1e-6
    assert np.max(np.abs(xs_d - xs_m)) < 1e-6
    assert np.linalg.norm(xs_d[-1]) < 1e-2


def test_cost_decay_eq4(model):
    Ad, Bd, K = model
    ctrl = _ddmpc(Ad, Bd, K)
    xs, us = _simulate(ctrl, Ad, Bd)
    J = np.array(ctrl.costs)
    t = np.arange(N_STATES, N_STATES + len(J))
    stage = np.einsum("ti,ij,tj->t", xs[t], Q, xs[t]) + R[0, 0] * us[t] ** 2
    assert np.max(J[1:] - (J[:-1] - stage[:-1])) < 1e-6


@pytest.mark.parametrize("scale", [0.6, 1.5])
def test_data_collection_gain_does_not_matter(model, scale):
    """Any stabilising gain used for the data experiment gives the same noise-free data-driven MPC loop."""
    Ad, Bd, K = model
    _, us_ref = _simulate(_mpc_te(Ad, Bd), Ad, Bd)
    _, us = _simulate(_ddmpc(Ad, Bd, scale * K), Ad, Bd)
    assert np.max(np.abs(us - us_ref)) < 1e-6


def test_insufficient_excitation_is_rejected(model):
    Ad, Bd, K = model
    u_d, y_d, _ = collect_data(lambda x, u: Ad @ x + Bd @ u, K, 100, 1.0, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="persistently exciting"):
        DataDrivenMPC(u_d, y_d, N_STATES, L, Q, R)
