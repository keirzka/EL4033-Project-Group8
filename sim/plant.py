"""6-DoF Nonlinear Quadrotor Plant (World ENU, Body FLU).

Frozen contract:
  QuadrotorPlant(params=QuadParams(), seed=0, noise_scale=1.0)
  .reset(seed=None)
  .initial_state(z0=1.0) -> x (12,)
  .step(x, u, gamma, wind, dt) -> (x_next, imu_meas, crashed)

State:    x = [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r]  (12, SI)
Control:  u = [u1, u2, u3, u4]  (N, commanded motor thrusts)
Fault:    gamma = [g1, g2, g3, g4]  (Loss of Effectiveness in [0, 1])
Wind:     wind = [wx, wy, wz]  (m/s, World ENU)
IMU:      imu_meas = [ax, ay, az, p, q, r]  (Body FLU, instantaneous at end of step)
"""
from typing import Optional, Tuple
import numpy as np
from .params import QuadParams


def rot_matrix(phi: float, theta: float, psi: float) -> np.ndarray:
    """Exact intrinsic Z-Y-X rotation matrix R = Rz(psi) @ Ry(theta) @ Rx(phi)
    mapping Body FLU vectors to World ENU vectors."""
    c_ph, s_ph = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)
    c_ps, s_ps = np.cos(psi), np.sin(psi)

    return np.array([
        [c_ps * c_th, c_ps * s_th * s_ph - s_ps * c_ph, c_ps * s_th * c_ph + s_ps * s_ph],
        [s_ps * c_th, s_ps * s_th * s_ph + c_ps * c_ph, s_ps * s_th * c_ph - c_ps * s_ph],
        [-s_th,       c_th * s_ph,                      c_th * c_ph],
    ], dtype=float)


def euler_rate_matrix(phi: float, theta: float, eps: float = 1e-6) -> np.ndarray:
    """Exact Z-Y-X Euler-rate kinematics matrix W(phi, theta): eta_dot = W @ omega,
    with a sign-preserving cos(theta) guard near +/-90 deg pitch."""
    c_ph, s_ph = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)

    if abs(c_th) < eps:
        c_th = eps if c_th >= 0.0 else -eps

    t_th = s_th / c_th
    sec_th = 1.0 / c_th

    return np.array([
        [1.0, s_ph * t_th,   c_ph * t_th],
        [0.0, c_ph,          -s_ph],
        [0.0, s_ph * sec_th, c_ph * sec_th],
    ], dtype=float)


def euler_rate_matrix_inv(phi: float, theta: float) -> np.ndarray:
    """Exact inverse of W(phi, theta): omega = W_inv(phi, theta) @ eta_dot."""
    c_ph, s_ph = np.cos(phi), np.sin(phi)
    c_th, s_th = np.cos(theta), np.sin(theta)

    return np.array([
        [1.0, 0.0,   -s_th],
        [0.0, c_ph,  s_ph * c_th],
        [0.0, -s_ph, c_ph * c_th],
    ], dtype=float)


class QuadrotorPlant:
    """Coupled 16-state (12 rigid-body + 4 lagged motor thrust) 6-DoF quadrotor plant."""

    def __init__(self, params: QuadParams = QuadParams(), seed: int = 0, noise_scale: float = 1.0):
        self.p = params
        self.M = params.M()
        self.J = np.asarray(params.J, dtype=float)
        self.J_inv = 1.0 / self.J
        self.seed = int(seed)
        self.noise_scale = float(noise_scale)
        self.rng = np.random.default_rng(self.seed)
        self.T = np.full(4, self.p.hover_thrust, dtype=float)
        self.bias_acc = np.zeros(3, dtype=float)
        self.bias_gyro = np.zeros(3, dtype=float)
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset internal motor lag states to hover thrust and initialize IMU biases."""
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        self.T = np.full(4, self.p.hover_thrust, dtype=float)
        if self.noise_scale == 0.0:
            self.bias_acc = np.zeros(3, dtype=float)
            self.bias_gyro = np.zeros(3, dtype=float)
        else:
            s = self.noise_scale
            self.bias_acc = self.rng.normal(0.0, self.p.bias_acc_init * s, 3)
            self.bias_gyro = self.rng.normal(0.0, self.p.bias_gyro_init * s, 3)

    def initial_state(self, z0: float = 1.0) -> np.ndarray:
        """Return level hover state at (0, 0, z0) with zero linear and angular velocity."""
        x = np.zeros(12, dtype=float)
        x[2] = float(z0)
        return x

    def _rhs(self, s: np.ndarray, u_sat: np.ndarray, gamma: np.ndarray, wind: np.ndarray) -> np.ndarray:
        """Continuous-time 16-state ODE derivative: ds/dt = f(s, u_sat, gamma, wind)."""
        P = self.p
        v = s[3:6]
        phi, theta, psi = s[6], s[7], s[8]
        w = s[9:12]
        T_nom = s[12:16]

        # 1. First-order motor thrust lag
        T_dot = (u_sat - T_nom) / P.tau_m

        # 2. Loss of Effectiveness applied AFTER motor lag
        T_eff = gamma * T_nom
        wrench = self.M @ T_eff
        Fz = wrench[0]
        tau = wrench[1:4]

        # 3. Rotation and body-frame linear aerodynamic drag
        R = rot_matrix(phi, theta, psi)
        v_air_b = R.T @ (v - wind)
        a_spec_b = np.array([0.0, 0.0, Fz / P.m], dtype=float) - (P.kd / P.m) * v_air_b

        # 4. World ENU translational acceleration
        v_dot = R @ a_spec_b
        v_dot[2] -= P.g

        # 5. Exact Z-Y-X Euler-angle kinematics
        eta_dot = euler_rate_matrix(phi, theta) @ w

        # 6. Newton-Euler rigid-body rotational dynamics
        w_dot = (tau - np.cross(w, self.J * w)) * self.J_inv

        ds = np.empty(16, dtype=float)
        ds[0:3] = v
        ds[3:6] = v_dot
        ds[6:9] = eta_dot
        ds[9:12] = w_dot
        ds[12:16] = T_dot
        return ds

    def step(
        self,
        x: np.ndarray,
        u: np.ndarray,
        gamma: np.ndarray,
        wind: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Advance coupled 16-state dynamics by dt using internal RK4 at dt_sim (200 Hz).

        u, gamma, and wind are held constant over all RK4 substeps.
        Returns (x_next, imu_meas, crashed) with imu_meas sampled instantaneously at step end.
        """
        P = self.p
        x_arr = np.asarray(x, dtype=float)
        u_sat = np.clip(np.asarray(u, dtype=float), 0.0, P.u_max)
        gamma_arr = np.asarray(gamma, dtype=float)
        wind_arr = np.asarray(wind, dtype=float)

        n_sub = max(1, int(round(dt / P.dt_sim)))
        h = float(dt) / n_sub

        s = np.empty(16, dtype=float)
        s[0:12] = x_arr
        s[12:16] = self.T

        for _ in range(n_sub):
            k1 = self._rhs(s, u_sat, gamma_arr, wind_arr)
            k2 = self._rhs(s + 0.5 * h * k1, u_sat, gamma_arr, wind_arr)
            k3 = self._rhs(s + 0.5 * h * k2, u_sat, gamma_arr, wind_arr)
            k4 = self._rhs(s + h * k3, u_sat, gamma_arr, wind_arr)
            s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        x_next = s[0:12].copy()
        self.T = s[12:16].copy()

        # Instantaneous end-of-step body-frame IMU specific force & angular rate
        T_eff = gamma_arr * self.T
        Fz = float(np.sum(T_eff))
        R = rot_matrix(x_next[6], x_next[7], x_next[8])
        v_air_b = R.T @ (x_next[3:6] - wind_arr)
        a_true_b = np.array([0.0, 0.0, Fz / P.m], dtype=float) - (P.kd / P.m) * v_air_b
        gyro_true_b = x_next[9:12]

        if self.noise_scale == 0.0:
            imu_meas = np.concatenate([a_true_b, gyro_true_b])
        else:
            ns = self.noise_scale
            sqrt_dt = np.sqrt(dt)
            self.bias_acc = self.bias_acc + self.rng.normal(0.0, P.bias_acc_rw * ns * sqrt_dt, 3)
            self.bias_gyro = self.bias_gyro + self.rng.normal(0.0, P.bias_gyro_rw * ns * sqrt_dt, 3)
            acc_meas = a_true_b + self.bias_acc + self.rng.normal(0.0, P.sigma_acc * ns, 3)
            gyro_meas = gyro_true_b + self.bias_gyro + self.rng.normal(0.0, P.sigma_gyro * ns, 3)
            imu_meas = np.concatenate([acc_meas, gyro_meas])

        tilt_lim = np.deg2rad(P.tilt_crash_deg)
        finite = bool(np.all(np.isfinite(x_next)) and np.all(np.isfinite(self.T)))
        crashed = bool(
            (not finite)
            or (x_next[2] <= 0.0)
            or (max(abs(x_next[6]), abs(x_next[7])) > tilt_lim)
        )
        return x_next, imu_meas, crashed
