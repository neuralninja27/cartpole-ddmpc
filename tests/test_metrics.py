import numpy as np

from cartpole.metrics import POS_LIMIT, THETA_FAIL, run_metrics

Q, R = np.eye(4), np.eye(1)


def _run(pos: float, theta: float, **kw):
    T = 100
    xs = np.zeros((T + 1, 4))
    xs[T // 2, 0], xs[T // 2, 2] = pos, theta
    return run_metrics(xs, np.zeros((T, 1)), Q, R, 0.02, **kw)


def test_clean_run_is_ok():
    m = _run(0.1, 0.05)
    assert m["ok"] and not m["diverged"] and not m["drifted"]


def test_fallen_pole_is_diverged():
    m = _run(0.1, THETA_FAIL + 0.01)
    assert m["diverged"] and not m["ok"]


def test_runaway_cart_with_upright_pole_is_drifted():
    m = _run(POS_LIMIT + 0.1, 0.05)
    assert m["drifted"] and not m["diverged"] and not m["ok"]


def test_theta_fail_is_overridable():
    assert _run(0.0, 1.0)["diverged"]
    assert _run(0.0, 1.0, theta_fail=np.pi / 2)["ok"]
