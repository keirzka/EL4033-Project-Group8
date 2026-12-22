"""4-Stage Cascaded PID Controller for World ENU / Body FLU Quadrotor.

Frozen contract:
  CascadedPIDController(params=QuadParams(), ...)
  .reset()
  .act(x_meas, ref) -> u (4 motor thrust commands in N, clipped to [0, u_max])

Cascade structure:
  1. Position PID (World ENU) + linear drag feedforward -> desired specific thrust vector
  2. Exact FLU tilt inversion (with tilt cone clamp) -> (phi_des, theta_des, Fz)
  3. Attitude P + yaw-rate feedforward + exact Z-Y-X inverse W_inv(phi, theta) -> omega_des
  4. Body-rate PI + gyroscopic feedforward (omega x J*omega) -> M_inv mixer clipped to [0, u_max]
"""
from typing import Mapping, Optional
import numpy as np
from .params import QuadParams
from .plant import euler_rate_matrix_inv


def _wrap_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class CascadedPIDController:
    """4-stage cascaded PID flight controller with exact FLU tilt & Z-Y-X rate inversion."""

    def __init__(
        self,
        params: QuadParams = QuadParams(),
        dt: float = 0.01,
        kp_pos: tuple = (9.0, 9.0, 11.0),
        ki_pos: tuple = (0.5, 0.5, 0.8),
        kd_pos: tuple = (5.4, 5.4, 6.2),
        kp_att: tuple = (8.0, 8.0, 4.0),
        kp_rate: tuple = (16.0, 16.0, 9.0),
        ki_rate: tuple = (4.0, 4.0, 2.0),
        tilt_max_deg: float = 30.0,
        rate_max: tuple = (6.0, 6.0, 4.0),
        int_pos_limit: tuple = (2.5, 2.5, 3.0),
        int_rate_limit: tuple = (2.0, 2.0, 1.5),
        int_pos_err_clamp: float = 0.15,
    ):
        self.p = params
        self.dt = float(dt)
        self.J = np.asarray(params.J, dtype=float)
        self.M_inv = params.M_inv()

        self.kp_pos = np.asarray(kp_pos, dtype=float)
        self.ki_pos = np.asarray(ki_pos, dtype=float)
        self.kd_pos = np.asarray(kd_pos, dtype=float)
        self.kp_att = np.asarray(kp_att, dtype=float)
        self.kp_rate = np.asarray(kp_rate, dtype=float)
        self.ki_rate = np.asarray(ki_rate, dtype=float)

        self.tilt_max_rad = float(np.deg2rad(tilt_max_deg))
        self.rate_max = np.asarray(rate_max, dtype=float)
        self.int_pos_limit = np.asarray(int_pos_limit, dtype=float)
        self.int_rate_limit = np.asarray(int_rate_limit, dtype=float)
        self.int_pos_err_clamp = float(int_pos_err_clamp)

        self.int_pos = np.zeros(3, dtype=float)
        self.int_rate = np.zeros(3, dtype=float)
        self.reset()

    def reset(self) -> None:
        """Clear position and body-rate integrators."""
        self.int_pos = np.zeros(3, dtype=float)
        self.int_rate = np.zeros(3, dtype=float)

    @staticmethod
    def _parse_ref(ref: Optional[Mapping]):
        """Parse minimal (e.g. {'z': 1.0}) or full trajectory reference dictionaries."""
        if ref is None:
            return np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3), 0.0, 0.0

        if "pos" in ref:
            pos_ref = np.asarray(ref["pos"], dtype=float)
        else:
            pos_ref = np.array(
                [float(ref.get("x", 0.0)), float(ref.get("y", 0.0)), float(ref.get("z", 1.0))],
                dtype=float,
            )

        vel_ref = np.asarray(ref.get("vel", (0.0, 0.0, 0.0)), dtype=float)
        acc_ref = np.asarray(ref.get("acc", (0.0, 0.0, 0.0)), dtype=float)
        yaw_ref = float(ref.get("yaw", 0.0))
        yaw_rate_ref = float(ref.get("yaw_rate", 0.0))
        return pos_ref, vel_ref, acc_ref, yaw_ref, yaw_rate_ref

    def act(self, x_meas: np.ndarray, ref: Optional[Mapping]) -> np.ndarray:
        """Compute 4-motor thrust commands u in [0, u_max] (N)."""
        P = self.p
        x = np.asarray(x_meas, dtype=float)
        pos = x[0:3]
        vel = x[3:6]
        phi, theta, psi = float(x[6]), float(x[7]), float(x[8])
        omega = x[9:12]

        pos_ref, vel_ref, acc_ref, yaw_ref, yaw_rate_ref = self._parse_ref(ref)

        # ---- Stage 1: Position PID (World ENU) + linear drag compensation ----
        e_pos = pos_ref - pos
        e_vel = vel_ref - vel

        a_des_unsat = (
            acc_ref
            + self.kp_pos * e_pos
            + self.ki_pos * self.int_pos
            + self.kd_pos * e_vel
        )
        # Desired world specific thrust vector: f_des = a_des + [0,0,g] + (kd/m)*v
        f_des = a_des_unsat + np.array([0.0, 0.0, P.g], dtype=float) + (P.kd / P.m) * vel

        # ---- Stage 2: Exact FLU tilt inversion with tilt cone clamp ----
        c_ps, s_ps = np.cos(psi), np.sin(psi)
        f_x_psi = c_ps * f_des[0] + s_ps * f_des[1]
        f_y_psi = -s_ps * f_des[0] + c_ps * f_des[1]
        f_z_raw = float(f_des[2])

        f_z_min = 0.2 * P.g
        f_z = max(f_z_raw, f_z_min)

        # Clamp total tilt angle to tilt_max_rad (default 30 deg)
        f_h_norm = float(np.hypot(f_x_psi, f_y_psi))
        f_h_max = f_z * float(np.tan(self.tilt_max_rad))
        tilt_clamped = f_h_norm > f_h_max and f_h_norm > 1e-12
        if tilt_clamped:
            scale = f_h_max / f_h_norm
            f_x_psi *= scale
            f_y_psi *= scale

        # Exact inversion of Ry(theta_d) @ Rx(phi_d) @ e3 = [sin(th)cos(ph), -sin(ph), cos(th)cos(ph)]^T
        f_norm = float(np.sqrt(f_x_psi * f_x_psi + f_y_psi * f_y_psi + f_z * f_z))
        phi_des = float(-np.arcsin(np.clip(f_y_psi / f_norm, -1.0, 1.0)))
        theta_des = float(np.arctan2(f_x_psi, f_z))

        # Collective thrust preserving vertical acceleration
        cos_tilt = max(float(np.cos(phi) * np.cos(theta)), 0.5)
        Fz_unsat = P.m * f_z / cos_tilt
        Fz = float(np.clip(Fz_unsat, 0.0, 4.0 * P.u_max))

        # Position integrator update with conditional anti-windup
        # Only accumulate small-error regime (prevents windup on large step jumps)
        e_pos_int = np.where(
            np.abs(e_pos) <= self.int_pos_err_clamp,
            e_pos,
            0.0,
        )
        pos_int_next = self.int_pos + e_pos_int * self.dt
        # Freeze horizontal integration if tilt-clamped and error pushes further into saturation
        if tilt_clamped:
            for idx in (0, 1):
                if e_pos_int[idx] * self.int_pos[idx] >= 0.0:
                    pos_int_next[idx] = self.int_pos[idx]
        # Freeze vertical integration if thrust is saturated in the same direction
        z_sat_hi = Fz_unsat > 4.0 * P.u_max
        z_sat_lo = f_z_raw < f_z_min
        if (z_sat_hi and e_pos_int[2] > 0.0) or (z_sat_lo and e_pos_int[2] < 0.0):
            pos_int_next[2] = self.int_pos[2]
        self.int_pos = np.clip(pos_int_next, -self.int_pos_limit, self.int_pos_limit)

        # ---- Stage 3: Attitude P + exact Z-Y-X Euler-to-body rate inverse ----
        e_phi = phi_des - phi
        e_theta = theta_des - theta
        e_psi = _wrap_angle(yaw_ref - psi)

        eta_dot_des = np.array([
            self.kp_att[0] * e_phi,
            self.kp_att[1] * e_theta,
            self.kp_att[2] * e_psi + yaw_rate_ref,
        ], dtype=float)

        omega_des = euler_rate_matrix_inv(phi, theta) @ eta_dot_des
        omega_des = np.clip(omega_des, -self.rate_max, self.rate_max)

        # ---- Stage 4: Body-rate PI + gyroscopic feedforward -> M_inv mixer ----
        e_omega = omega_des - omega
        tau_fb = self.J * (self.kp_rate * e_omega + self.ki_rate * self.int_rate)
        tau_ff = np.cross(omega, self.J * omega)
        tau = tau_fb + tau_ff

        u_raw = self.M_inv @ np.array([Fz, tau[0], tau[1], tau[2]], dtype=float)
        u = np.clip(u_raw, 0.0, P.u_max)

        # Rate integrator update with conditional anti-windup on motor saturation
        motor_sat = bool(np.any((u_raw < 0.0) | (u_raw > P.u_max)))
        rate_int_next = self.int_rate + e_omega * self.dt
        if motor_sat:
            for idx in range(3):
                if e_omega[idx] * self.int_rate[idx] > 0.0:
                    rate_int_next[idx] = self.int_rate[idx]
        self.int_rate = np.clip(rate_int_next, -self.int_rate_limit, self.int_rate_limit)

        return u
