"""Plant parameters for a 450 mm-class X-frame quadrotor (World ENU, Body FLU).

Everything that depends on the plant (detectors, mock, pipeline) reads parameters from here
so that plant properties remain consistent across the codebase.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class QuadParams:
    m: float = 1.2                       # kg, total mass
    g: float = 9.81                      # m/s^2, gravity
    l: float = 0.225                     # m, arm length (450 mm motor-to-motor)
    J: tuple = (0.0123, 0.0123, 0.0224)  # kg m^2, diagonal inertia (Jx, Jy, Jz)
    c_tau: float = 0.016                 # m, yaw torque-to-thrust ratio (k_Q / k_T)
    tau_m: float = 0.03                  # s, first-order motor thrust lag time constant
    kd: float = 0.15                     # N s/m, linear aerodynamic drag coefficient
    sigma_acc: float = 0.08              # m/s^2, accelerometer white noise std
    sigma_gyro: float = 0.006            # rad/s, gyroscope white noise std
    bias_acc_init: float = 0.03          # m/s^2, initial accelerometer bias std
    bias_gyro_init: float = 0.002        # rad/s, initial gyroscope bias std
    bias_acc_rw: float = 0.004           # m/s^2 / sqrt(s), accelerometer bias random walk
    bias_gyro_rw: float = 0.0005         # rad/s / sqrt(s), gyroscope bias random walk
    u_max_factor: float = 2.5            # per-motor max thrust = factor * hover thrust
    dt_sim: float = 0.005                # s, internal RK4 integration step (200 Hz)
    tilt_crash_deg: float = 75.0         # deg, roll/pitch crash threshold

    @property
    def hover_thrust(self) -> float:
        return self.m * self.g / 4.0

    @property
    def u_max(self) -> float:
        return self.u_max_factor * self.hover_thrust

    def M(self) -> np.ndarray:
        """Allocation matrix from the work plan: [Fz, tx, ty, tz]^T = M diag(gamma) u.
        Motor 1=FR(CCW), 2=FL(CW), 3=BL(CCW), 4=BR(CW); frame FLU."""
        a = self.l / np.sqrt(2.0)
        c = self.c_tau
        return np.array([[1, 1, 1, 1],
                         [-a, a, a, -a],
                         [-a, -a, a, a],
                         [c, -c, c, -c]], dtype=float)

    def M_inv(self) -> np.ndarray:
        """Exact analytical inverse of M(): u = M_inv @ [Fz, tx, ty, tz]^T."""
        inv_a = np.sqrt(2.0) / self.l
        inv_c = 1.0 / self.c_tau
        return 0.25 * np.array([[1.0, -inv_a, -inv_a, inv_c],
                                [1.0, inv_a, -inv_a, -inv_c],
                                [1.0, inv_a, inv_a, inv_c],
                                [1.0, -inv_a, inv_a, -inv_c]], dtype=float)
