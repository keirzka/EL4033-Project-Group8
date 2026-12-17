import numpy as np
from sim.params import QuadParams
from detectors.residual_thresh import ResidualThreshold

P = QuadParams()
M = P.M()
J = np.asarray(P.J)
Lam = np.diag([1 / P.m, 1 / J[0], 1 / J[1], 1 / J[2]])


def run(gamma, n=25, tau=3.0, dt=0.01):
    det = ResidualThreshold(P.m, P.J, M, [0.05, 0.1, 0.1, 0.1], tau, L=3)
    u = np.full(4, P.hover_thrust)
    w = np.zeros(3)
    out = []
    for _ in range(n):
        y = Lam @ M @ (np.asarray(gamma) * u)           # [az, pdot, qdot, rdot]
        w = w + dt * y[1:]
        imu = np.array([0, 0, y[0], *w])
        out.append(det.update(imu, u, dt))
    return out


def test_healthy_no_alarm():
    assert all(c == 0 for c, _, _ in run(np.ones(4)))


def test_isolation_each_motor():
    for i in range(4):
        g = np.ones(4); g[i] = 0.5
        assert run(g)[-1][0] == i + 1


def test_reset_clears_state():
    det = ResidualThreshold(P.m, P.J, M, [0.05, 0.1, 0.1, 0.1], 3.0)
    det.update(np.array([0, 0, 9.8, 0.1, 0.1, 0.1]), np.full(4, P.hover_thrust), 0.01)
    det.reset()
    assert det.w_prev is None and det.buf == []
