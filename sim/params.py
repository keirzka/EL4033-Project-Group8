"""Plant parameters. PLACEHOLDER VALUES: R1 replaces them with the real plant parameters.

Everything that depends on the plant (detectors, mock, pipeline) reads parameters from here
so that swapping in R1's numbers is a one-file change.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class QuadParams:
    m: float = 1.2                      # kg            PLACEHOLDER
    g: float = 9.81
    l: float = 0.17                     # arm length, m PLACEHOLDER
    J: tuple = (0.0123, 0.0123, 0.0224) # kg m^2, diagonal PLACEHOLDER
    c_tau: float = 0.016                # k_Q / k_T     PLACEHOLDER
    tau_m: float = 0.03                 # motor lag, s
    kd: float = 0.1                     # linear drag coeff, N s/m PLACEHOLDER
    sigma_acc: float = 0.05             # m/s^2         PLACEHOLDER
    sigma_gyro: float = 0.005           # rad/s         PLACEHOLDER
    u_max_factor: float = 2.0           # per-motor max = factor * hover thrust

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
