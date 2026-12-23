"""Unit and integration tests for R3 classical estimators (EKF+chi2 and 7-state AEKF+CUSUM)."""
import numpy as np
from sim.params import QuadParams
from sim.plant import QuadrotorPlant
from sim.controller import CascadedPIDController
from detectors.ekf_chi2 import EKFChi2
from detectors.aekf_cusum import AEKFCUSUM
from detectors import registry
from pipeline.run_episode import run_episode

P = QuadParams()
M = P.M()
J = np.asarray(P.J, dtype=float)
Lam = np.diag([1.0 / P.m, 1.0 / J[0], 1.0 / J[1], 1.0 / J[2]])


def _simulate_ideal(det, gamma, n=40, dt=0.01):
    """Feed noiseless nominal body-frame dynamics (no lag, no wind) into a detector."""
    det.reset()
    u = np.full(4, P.hover_thrust, dtype=float)
    w = np.zeros(3, dtype=float)
    out = []
    for _ in range(n):
        wrench = M @ (np.asarray(gamma, dtype=float) * u)
        az = wrench[0] / P.m
        w_dot = (wrench[1:4] - np.cross(w, J * w)) / J
        w = w + dt * w_dot
        imu = np.array([0.0, 0.0, az, w[0], w[1], w[2]], dtype=float)
        out.append(det.update(imu, u, dt))
    return out


def test_ekf_chi2_healthy_no_alarm():
    cfg = dict(q_omega=1e-3, r_gyro=2e-4, r_az=0.1, window=3, tau=20.0)
    det = EKFChi2(P, cfg)
    out = _simulate_ideal(det, np.ones(4), n=40)
    assert all(c == 0 for c, _, _ in out)
    assert all(s < 1e-6 for _, s, _ in out)


def test_ekf_chi2_isolation_each_motor():
    cfg = dict(q_omega=1e-3, r_gyro=2e-4, r_az=0.1, window=3, tau=20.0)
    det = EKFChi2(P, cfg)
    for i in range(4):
        g = np.ones(4)
        g[i] = 0.5
        out = _simulate_ideal(det, g, n=25)
        cls, score, info = out[-1]
        assert score > cfg["tau"]
        assert cls == i + 1
        assert info["gamma_hat"] is None
        assert info["raw_stat"].shape == (4,)


def test_ekf_chi2_reset_clears_state():
    cfg = dict(q_omega=1e-3, r_gyro=2e-4, r_az=0.1, window=3, tau=20.0)
    det = EKFChi2(P, cfg)
    det.update(np.array([0.0, 0.0, 7.0, 0.2, -0.1, 0.05]), np.full(4, P.hover_thrust), 0.01)
    det.reset()
    assert np.allclose(det.w, 0.0)
    assert np.allclose(det.P, det.P0)
    assert len(det._nis_buf) == 0


def test_aekf_cusum_healthy_no_alarm():
    cfg = dict(q_omega=1e-3, q_gamma=3e-4, r_gyro=2e-4, r_az=0.16, nu=0.08, h=1.0)
    det = AEKFCUSUM(P, cfg)
    out = _simulate_ideal(det, np.ones(4), n=50)
    assert all(c == 0 for c, _, _ in out)
    assert all(s == 0.0 for _, s, _ in out)
    assert np.allclose(out[-1][2]["gamma_hat"], np.ones(4), atol=1e-6)


def test_aekf_cusum_gamma_convergence_and_isolation():
    cfg = dict(q_omega=1e-3, q_gamma=1e-3, r_gyro=2e-4, r_az=0.16, nu=0.08, h=1.0)
    det = AEKFCUSUM(P, cfg)
    for i in range(4):
        g = np.ones(4)
        g[i] = 0.5
        out = _simulate_ideal(det, g, n=60)
        cls, score, info = out[-1]
        gh = info["gamma_hat"]
        assert gh.shape == (4,)
        assert abs(gh[i] - 0.5) < 0.05
        for j in range(4):
            if j != i:
                assert abs(gh[j] - 1.0) < 0.05
        assert np.isclose(score, float(np.max(info["raw_stat"])))
        assert score > cfg["h"]
        assert cls == i + 1


def test_aekf_cusum_reset_clears_state():
    cfg = dict(q_omega=1e-3, q_gamma=3e-4, r_gyro=2e-4, r_az=0.16, nu=0.08, h=1.0)
    det = AEKFCUSUM(P, cfg)
    det.update(np.array([0.0, 0.0, 6.0, 0.3, -0.2, 0.1]), np.full(4, P.hover_thrust), 0.01)
    det.reset()
    assert np.allclose(det.x, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert np.allclose(det.P, det.P0)
    assert np.allclose(det.g, 0.0)


def test_aekf_local_observability_rank():
    cfg = dict(q_omega=1e-3, q_gamma=3e-4, r_gyro=2e-4, r_az=0.16, nu=0.08, h=1.0)
    det = AEKFCUSUM(P, cfg)
    u_hov = np.full(4, P.hover_thrust, dtype=float)
    O_hov = det.observability_matrix(np.zeros(3), u_hov, dt=0.01)
    assert O_hov.shape == (8, 7)
    assert np.linalg.matrix_rank(O_hov) == 7

    # Rank drops when any motor thrust command vanishes
    for i in range(4):
        u_zero = u_hov.copy()
        u_zero[i] = 0.0
        O_deg = det.observability_matrix(np.zeros(3), u_zero, dt=0.01)
        assert np.linalg.matrix_rank(O_deg) == 6

    # Rank drops to 3 when all thrusts vanish (only omega observable)
    O_all_zero = det.observability_matrix(np.zeros(3), np.zeros(4), dt=0.01)
    assert np.linalg.matrix_rank(O_all_zero) == 3


def test_analytical_jacobians_match_finite_difference():
    """Check EKFChi2._A_omega, AEKFCUSUM._jacobian_A, and H_k against central finite differences."""
    P_asym = QuadParams(J=(0.011, 0.015, 0.023))  # asymmetric J exercises all 6 off-diagonal terms
    u = np.array([1.8, 3.4, 2.1, 4.0], dtype=float)
    w = np.array([0.7, -1.2, 0.9], dtype=float)
    gamma = np.array([0.6, 1.0, 0.85, 0.3], dtype=float)
    eps = 1e-7

    # 1. EKFChi2: df_omega / dw
    ekf = EKFChi2(P_asym, {})
    A_ekf = ekf._A_omega(w)
    alpha_cmd = ekf.Jinv_Mtau @ u
    A_ekf_fd = np.zeros((3, 3), dtype=float)
    for j in range(3):
        dw = np.zeros(3); dw[j] = eps
        fp = ekf._f_omega_from_acc(w + dw, alpha_cmd)
        fm = ekf._f_omega_from_acc(w - dw, alpha_cmd)
        A_ekf_fd[:, j] = (fp - fm) / (2.0 * eps)
    assert np.allclose(A_ekf, A_ekf_fd, atol=1e-7, rtol=1e-7)

    # 2. AEKFCUSUM: df / dx_a for full 7-state x_a = [w, gamma]
    aekf = AEKFCUSUM(P_asym, {})
    x_a = np.concatenate([w, gamma])
    A_aekf = aekf._jacobian_A(w, u)

    def f_full(x):
        out = np.zeros(7, dtype=float)
        out[:3] = aekf._f_omega_from_acc(x[:3], aekf.Jinv_Mtau @ (x[3:7] * u))
        return out

    A_aekf_fd = np.zeros((7, 7), dtype=float)
    for j in range(7):
        dx = np.zeros(7); dx[j] = eps
        A_aekf_fd[:, j] = (f_full(x_a + dx) - f_full(x_a - dx)) / (2.0 * eps)
    assert np.allclose(A_aekf, A_aekf_fd, atol=1e-7, rtol=1e-7)

    # 3. AEKFCUSUM measurement Jacobian H_k vs dh / dx_a
    H = aekf._H.copy()
    H[3, 3:7] = u / P_asym.m

    def h_meas(x):
        return np.array([x[0], x[1], x[2], float(np.sum(x[3:7] * u)) / P_asym.m], dtype=float)

    H_fd = np.zeros((4, 7), dtype=float)
    for j in range(7):
        dx = np.zeros(7); dx[j] = eps
        H_fd[:, j] = (h_meas(x_a + dx) - h_meas(x_a - dx)) / (2.0 * eps)
    assert np.allclose(H, H_fd, atol=1e-7, rtol=1e-7)


def test_registry_and_episode_integration():
    dets = [registry.build("ekf_chi2", P), registry.build("aekf_cusum", P)]
    assert [d.name for d in dets] == ["ekf_chi2", "aekf_cusum"]

    spec = dict(
        scenario="T_R3", profile="hover", seed=1400, rep=0,
        fault_motor=2, severity=0.5, fault_type="step",
        wind=False, noise_scale=1.0, maneuver="dynamic",
    )
    ep = run_episode(spec, dets, params=P, plant_cls=QuadrotorPlant, controller_cls=CascadedPIDController)
    for name in ("ekf_chi2", "aekf_cusum"):
        d = ep["det"][name]
        assert d["pred_class"].shape == (len(ep["t"]),)
        assert d["score"].shape == (len(ep["t"]),)
        assert d["raw_stat"].shape == (len(ep["t"]), 4)
        assert d["gamma_hat"].shape == (len(ep["t"]), 4)
    assert np.all(np.isnan(ep["det"]["ekf_chi2"]["gamma_hat"]))
    assert np.all(np.isfinite(ep["det"]["aekf_cusum"]["gamma_hat"]))

    # Both detectors should detect and isolate Motor 2 after t_f
    kf = int(np.searchsorted(ep["t"], ep["meta"]["t_f"]))
    for name in ("ekf_chi2", "aekf_cusum"):
        post = ep["det"][name]["pred_class"][kf:]
        nz = post[post != 0]
        assert nz.size >= 3
        assert int(np.bincount(nz).argmax()) == 2
