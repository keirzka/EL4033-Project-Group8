"""Unit and integration tests for the R1 Quadrotor & Fault Simulator (sim/)."""
import numpy as np
import pytest

from sim import (
    QuadParams,
    QuadrotorPlant,
    CascadedPIDController,
    WindModel,
    get_reference,
    fault_gamma,
)
from detectors.dummy import DummyDetector
from detectors.residual_thresh import ResidualThreshold
from pipeline.run_episode import run_episode, make_gamma


def test_allocation_matrix_rank_det_and_exact_inverse():
    P = QuadParams()
    M = P.M()
    M_inv = P.M_inv()

    assert M.shape == (4, 4)
    assert M_inv.shape == (4, 4)
    assert np.linalg.matrix_rank(M) == 4
    assert np.isclose(np.linalg.det(M), -8.0 * (P.l ** 2) * P.c_tau, rtol=1e-12, atol=1e-15)
    assert np.allclose(M @ M_inv, np.eye(4), atol=1e-12)
    assert np.allclose(M_inv @ M, np.eye(4), atol=1e-12)


def test_noiseless_hover_trim():
    P = QuadParams()
    plant = QuadrotorPlant(P, seed=42, noise_scale=0.0)
    x = plant.initial_state(z0=1.2)
    u_hov = np.full(4, P.hover_thrust, dtype=float)

    for _ in range(100):
        x, imu, crashed = plant.step(x, u_hov, np.ones(4), np.zeros(3), dt=0.01)
        assert not crashed

    assert np.allclose(x[0:3], [0.0, 0.0, 1.2], atol=1e-12)
    assert np.allclose(x[3:12], 0.0, atol=1e-12)
    assert np.allclose(imu, [0.0, 0.0, P.g, 0.0, 0.0, 0.0], atol=1e-12)


def test_free_fall_physics():
    P = QuadParams(kd=0.0)
    plant = QuadrotorPlant(P, seed=0, noise_scale=0.0)
    plant.T[:] = 0.0
    x = plant.initial_state(z0=10.0)
    dt = 0.01
    for _ in range(100):
        x, imu, crashed = plant.step(x, np.zeros(4), np.ones(4), np.zeros(3), dt)
        assert not crashed

    assert np.isclose(x[2], 10.0 - 0.5 * P.g * (1.0 ** 2), atol=1e-10)
    assert np.isclose(x[5], -P.g * 1.0, atol=1e-10)
    assert np.allclose(imu, 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "motor,expected_signs",
    [
        (1, (-1, +1, +1, -1)),  # FR (CCW)
        (2, (-1, -1, +1, +1)),  # FL (CW)
        (3, (-1, -1, -1, -1)),  # BL (CCW)
        (4, (-1, +1, -1, +1)),  # BR (CW)
    ],
)
def test_per_motor_fault_sensitivity_signs(motor, expected_signs):
    P = QuadParams()
    plant = QuadrotorPlant(P, seed=0, noise_scale=0.0)
    x0 = plant.initial_state(z0=1.0)
    u_hov = np.full(4, P.hover_thrust, dtype=float)
    gamma = fault_gamma(t=1.0, motor=motor, severity=0.5, t_f=0.0, fault_type="step")

    _, imu, crashed = plant.step(x0, u_hov, gamma, np.zeros(3), dt=0.01)
    assert not crashed
    da_z = imu[2] - P.g
    dp, dq, dr = imu[3], imu[4], imu[5]
    signs = tuple(int(np.sign(v)) for v in (da_z, dp, dq, dr))
    assert signs == expected_signs


def test_healthy_figure8_stability_nominal_and_wind():
    P = QuadParams()
    dt = 0.01
    n = 800

    for with_wind in (False, True):
        plant = QuadrotorPlant(P, seed=7, noise_scale=1.0)
        ctrl = CascadedPIDController(P, dt=dt)
        gusts = [{"t_start": 3.0, "duration": 1.0, "amp": [3.0, -2.0, 0.4]}] if with_wind else None
        wind = WindModel(enabled=with_wind, tau=1.5, sigma=(1.0, 1.0, 0.3), gusts=gusts, seed=17)
        x = plant.initial_state(z0=1.0)
        errs = []
        for k in range(n):
            t = k * dt
            ref = get_reference("figure8", t, z0=1.0)
            u = ctrl.act(x, ref)
            w = wind.step(dt, t=t)
            x, _, crashed = plant.step(x, u, np.ones(4), w, dt)
            assert not crashed, f"Figure-8 crashed (with_wind={with_wind}) at t={t:.2f}s"
            errs.append(np.linalg.norm(x[0:3] - ref["pos"]))
        rmse = float(np.sqrt(np.mean(np.square(errs))))
        assert rmse < (0.15 if not with_wind else 0.50)


def test_fault_gamma_matches_pipeline_make_gamma():
    for fault_type, ramp_s in [("none", 0.0), ("step", 0.0), ("ramp", 2.0)]:
        spec = dict(fault_motor=2 if fault_type != "none" else 0, severity=0.5,
                    fault_type=fault_type, ramp_s=ramp_s)
        for t in (0.0, 2.5, 3.0, 4.0, 5.5):
            g1 = fault_gamma(t, motor=spec["fault_motor"], severity=spec["severity"],
                             t_f=3.0, fault_type=fault_type, ramp_s=ramp_s)
            g2 = make_gamma(spec, t, t_f=3.0)
            assert np.allclose(g1, g2, atol=1e-15)


def test_drop_in_pipeline_run_episode():
    P = QuadParams()
    dets = [
        DummyDetector(),
        ResidualThreshold(P.m, P.J, P.M(), [0.08, 0.5, 0.5, 0.5], 6.0),
    ]

    # Healthy hover episode
    spec_healthy = dict(
        scenario="S4", profile="hover", seed=123, rep=0,
        fault_motor=0, severity=1.0, fault_type="none",
        wind=True, noise_scale=2.5,
    )
    ep_h = run_episode(
        spec_healthy, dets, params=P,
        plant_cls=QuadrotorPlant, controller_cls=CascadedPIDController,
    )
    assert np.isnan(ep_h["t_crash"]), "Healthy hover should not crash in run_episode"
    assert len(ep_h["t"]) == 800
    assert ep_h["x"].shape == (800, 12)
    assert ep_h["imu"].shape == (800, 6)

    # Faulty episode (total failure on Motor 1)
    spec_fault = dict(
        scenario="S1", profile="hover", seed=124, rep=0,
        fault_motor=1, severity=0.0, fault_type="step",
        wind=False, noise_scale=1.0,
    )
    ep_f = run_episode(
        spec_fault, dets, params=P,
        plant_cls=QuadrotorPlant, controller_cls=CascadedPIDController,
    )
    assert 2.0 <= ep_f["meta"]["t_f"] <= 5.5
    assert not np.isnan(ep_f["t_tilt60"])
    assert set(ep_f["det"].keys()) == {"dummy", "residual_thresh"}
