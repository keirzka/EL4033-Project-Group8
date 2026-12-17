"""MockController: simple PD hover controller. Replaced by R1's cascaded PID.
Contract (frozen): controller.reset(); controller.act(x_meas, ref) -> u (4 motor thrusts, N)
ref: dict with optional 'z' (m). The mock ignores profile/trajectory and only holds altitude and level attitude."""
import numpy as np
from .params import QuadParams


class MockController:
    def __init__(self, params: QuadParams = QuadParams()):
        self.p = params
        self.Minv = np.linalg.pinv(params.M())
        self.reset()

    def reset(self):
        pass

    def act(self, x_meas, ref):
        P = self.p
        z_ref = (ref or {}).get("z", 1.0)
        z, vz = x_meas[2], x_meas[5]
        phi, theta, psi = x_meas[6:9]
        pqr = x_meas[9:12]
        az_cmd = 6.0 * (z_ref - z) - 4.0 * vz
        Fz = P.m * (P.g + az_cmd) / max(0.5, np.cos(phi) * np.cos(theta))
        J = np.asarray(P.J)
        tx = J[0] * (40.0 * (0.0 - phi) - 10.0 * pqr[0])
        ty = J[1] * (40.0 * (0.0 - theta) - 10.0 * pqr[1])
        tz = J[2] * (-5.0 * pqr[2])
        u = self.Minv @ np.array([Fz, tx, ty, tz])
        return np.clip(u, 0.0, P.u_max)
