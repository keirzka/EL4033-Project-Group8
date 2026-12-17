"""Static residual threshold detector (R2). Baseline without stochastic filtering.

Nominal model (all gamma = 1, no motor lag, no wind) predicts [a_z, pdot, qdot, rdot] from u and the gyro;
the residual is whitened per channel, smoothed by an L-sample moving average, and compared to tau.
Isolation = direction of the residual versus the signature of each motor.
"""
import time
import numpy as np


class ResidualThreshold:
    name = "residual_thresh"

    def __init__(self, m, J, M, sigma, tau, L=3):
        self.J, self.M = np.asarray(J, dtype=float), np.asarray(M, dtype=float)
        self.Lam = np.diag([1.0 / m, 1.0 / self.J[0], 1.0 / self.J[1], 1.0 / self.J[2]])
        self.sigma, self.tau, self.L = np.asarray(sigma, dtype=float), tau, L
        self.reset()

    @classmethod
    def from_config(cls, params, cfg):
        return cls(params.m, params.J, params.M(), cfg["sigma"], cfg["tau"], cfg.get("L", 3))

    def reset(self):
        self.w_prev, self.buf = None, []

    def nominal(self, u, w):
        Jx, Jy, Jz = self.J
        p, q, r = w
        gyro = np.array([0.0, (Jy - Jz) / Jx * q * r, (Jz - Jx) / Jy * p * r, (Jx - Jy) / Jz * p * q])
        return self.Lam @ self.M @ np.asarray(u) + gyro

    def update(self, imu, u, dt):
        t0 = time.perf_counter()
        w = np.asarray(imu[3:6], dtype=float)
        if self.w_prev is None:                      # first step: no difference available yet
            self.w_prev = w
            return 0, 0.0, dict(gamma_hat=None, infer_ms=0.0, raw_stat=np.zeros(4))
        y = np.array([imu[2], *((w - self.w_prev) / dt)])
        self.w_prev = w
        r = (y - self.nominal(u, w)) / self.sigma
        self.buf = (self.buf + [r])[-self.L:]
        rbar = np.mean(self.buf, axis=0)
        score = float(np.max(np.abs(rbar)))
        cls = 0
        if score > self.tau:
            S = (self.Lam @ self.M * np.asarray(u)) / self.sigma[:, None]   # column i = motor i signature
            cos = (-S.T @ rbar) / (np.linalg.norm(S, axis=0) * np.linalg.norm(rbar) + 1e-9)
            cls = int(np.argmax(cos)) + 1
        info = dict(gamma_hat=None, infer_ms=1e3 * (time.perf_counter() - t0), raw_stat=rbar)
        return cls, score, info
