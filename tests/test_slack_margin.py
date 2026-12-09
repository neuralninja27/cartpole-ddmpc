"""The dropped constraint (6d) is logged at every solve of the robust scheme."""
import numpy as np

from cartpole.data_driven_mpc import DataDrivenMPC, DataDrivenMPCController, collect_data
from cartpole.lqr import dlqr
from cartpole.plant import DT, CartPoleParams, discretise, linearise

Q, R = np.diag([1.0, 1.0, 10.0, 1.0]), np.array([[0.1]])
EPS = 0.001


def test_robust_controller_logs_finite_slack_margins():
    Ad, Bd = discretise(*linearise(CartPoleParams()), DT)
    K = dlqr(Ad, Bd, Q, R)[0]
    u_d, y_d, _ = collect_data(lambda x, u: Ad @ x + Bd @ u, K, 400, 3.0, noise_bound=EPS, u_max=15.0,
                               rng=np.random.default_rng(0))
    mpc = DataDrivenMPC(u_d, y_d, 4, 75, Q, R, u_bounds=(-15.0, 15.0), lam_alpha_eps=10.0, lam_sigma=1000.0)
    ctrl = DataDrivenMPCController(mpc, n_step=4, u_max=15.0, eps_bar=EPS)
    x = np.array([0.0, 0.0, 0.05, 0.0])
    rng = np.random.default_rng(1)
    for _ in range(20):
        u = ctrl(x + rng.uniform(-EPS, EPS, 4))
        x = Ad @ x + Bd[:, 0] * u
    assert len(ctrl.slack_margins) == 4  # solves at steps 4, 8, 12, 16
    assert np.all(np.isfinite(ctrl.slack_margins))


def test_nominal_scheme_logs_nothing():
    Ad, Bd = discretise(*linearise(CartPoleParams()), DT)
    K = dlqr(Ad, Bd, Q, R)[0]
    u_d, y_d, _ = collect_data(lambda x, u: Ad @ x + Bd @ u, K, 400, 1.0, u_max=15.0, rng=np.random.default_rng(0))
    ctrl = DataDrivenMPCController(DataDrivenMPC(u_d, y_d, 4, 75, Q, R, u_bounds=(-15.0, 15.0)), eps_bar=0.0)
    x = np.array([0.0, 0.0, 0.05, 0.0])
    for _ in range(8):
        x = Ad @ x + Bd[:, 0] * ctrl(x)
    assert ctrl.slack_margins == []
