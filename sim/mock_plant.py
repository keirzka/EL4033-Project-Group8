"""MockPlant: stand-in for R1's plant, same signature, simplified physics.

NOT the real plant. Purpose: let R2/R3/R4/R5 build and test pipelines before R1's plant lands.
Contract (frozen): plant.step(x, u, gamma, wind, dt) -> (x_next, imu_meas, crashed)
  x = [px,py,pz,vx,vy,vz,phi,theta,psi,p,q,r]   u = 4 motor thrust commands (N)
  imu_meas = [ax,ay,az,p,q,r], measured at the END of the interval in which u was applied.
"""
import numpy as np
from .params import QuadParams


class MockPlant:
    def __init__(self, params: QuadParams = QuadParams(), seed: int = 0, noise_scale: float = 1.0):
        self.p = params
        self.M = params.M()
        self.rng = np.random.default_rng(seed)
        self.noise_scale = noise_scale
        self.reset()

    def reset(self):
        self.T = np.full(4, self.p.hover_thrust)      # actual motor thrust (lag state)

    def initial_state(self, z0: float = 1.0) -> np.ndarray:
        x = np.zeros(12)
        x[2] = z0
        return x

    def step(self, x, u, gamma, wind, dt, n_sub: int = 2):
        P = self.p
        x = np.array(x, dtype=float)
        h = dt / n_sub
        J = np.asarray(P.J)
        u_sat = np.clip(u, 0.0, P.u_max)
        wind = np.asarray(wind, dtype=float)
        for _ in range(n_sub):
            self.T += h / P.tau_m * (u_sat - self.T)
            Fz, tx, ty, tz = self.M @ (np.asarray(gamma) * self.T)
            phi, theta, psi = x[6:9]
            w = x[9:12]
            wdot = (np.array([tx, ty, tz]) - np.cross(w, J * w)) / J
            v = x[3:6]
            a = np.array([Fz / P.m * (np.sin(theta) * np.cos(psi) + np.sin(phi) * np.sin(psi)),
                          Fz / P.m * (np.sin(theta) * np.sin(psi) - np.sin(phi) * np.cos(psi)),
                          Fz / P.m * np.cos(phi) * np.cos(theta) - P.g])
            a -= P.kd / P.m * (v - wind)
            x[0:3] += v * h
            x[3:6] += a * h
            x[6:9] += w * h               # small-angle approximation of Euler rates
            x[9:12] += wdot * h
        drag = -P.kd / P.m * (x[3:6] - wind)
        Fz = (self.M @ (np.asarray(gamma) * self.T))[0]
        s = self.noise_scale
        acc = np.array([drag[0], drag[1], Fz / P.m + drag[2]])
        acc = acc + self.rng.normal(0.0, P.sigma_acc * s, 3)
        gyro = x[9:12] + self.rng.normal(0.0, P.sigma_gyro * s, 3)
        imu = np.concatenate([acc, gyro])
        crashed = bool(x[2] <= 0.0 or abs(x[6]) > np.deg2rad(75) or abs(x[7]) > np.deg2rad(75))
        return x, imu, crashed
