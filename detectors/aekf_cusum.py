"""7-state body-frame Augmented EKF + per-motor one-sided CUSUM (owner: R3).

Augmented state: x_a = [p, q, r, gamma_1, gamma_2, gamma_3, gamma_4]^T
Measurement:     y   = [p, q, r, a_z]^T  where a_z = (1/m) * u^T gamma
Dynamics:        w_dot = J^{-1} (M_tau diag(u) gamma - w x J w),  gamma_dot = w_gamma (random walk)
CUSUM per motor: e_i(k) = 1 - gamma_hat_i(k)
                 g_i(k) = max(0, g_i(k-1) + e_i(k) - nu)
                 score  = max_i g_i(k),  raw alarm iff score > h,  class = argmax_i g_i + 1
"""
import time
import numpy as np


class AEKFCUSUM:
    name = "aekf_cusum"

    def __init__(self, params, cfg):
        self.p = params
        self.m = float(params.m)
        self.inv_m = 1.0 / self.m
        self.J = np.asarray(params.J, dtype=float)
        self.Jx, self.Jy, self.Jz = float(self.J[0]), float(self.J[1]), float(self.J[2])
        self.J_inv = 1.0 / self.J
        self.c_x = (self.Jy - self.Jz) / self.Jx
        self.c_y = (self.Jz - self.Jx) / self.Jy
        self.c_z = (self.Jx - self.Jy) / self.Jz
        self.u_max = float(params.u_max)
        M = params.M()
        self.M_tau = M[1:4, :].copy()                       # (3, 4) torque allocation
        self.Jinv_Mtau = self.J_inv[:, None] * self.M_tau   # (3, 4)

        # Process noise covariance Q = diag(q_omega (3), q_gamma (4))
        q_w = np.broadcast_to(np.asarray(cfg.get("q_omega", [1.0e-3, 1.0e-3, 1.0e-3]), dtype=float), (3,)).copy()
        q_g = np.broadcast_to(np.asarray(cfg.get("q_gamma", 1.0e-3), dtype=float), (4,)).copy()
        self.Q = np.diag(np.concatenate([q_w, q_g]))

        # Measurement noise covariance R = diag(r_gyro (3), r_az (1))
        r_w = np.broadcast_to(np.asarray(cfg.get("r_gyro", [1.0e-4, 1.0e-4, 1.0e-4]), dtype=float), (3,)).copy()
        r_az = float(cfg.get("r_az", 1.0e-1))
        self.R = np.diag(np.concatenate([r_w, [r_az]]))

        # Initial covariance P0 = diag(p0_omega (3), p0_gamma (4))
        p0_w = np.broadcast_to(np.asarray(cfg.get("p0_omega", [1.0e-2, 1.0e-2, 1.0e-2]), dtype=float), (3,)).copy()
        p0_g = np.broadcast_to(np.asarray(cfg.get("p0_gamma", 1.0e-2), dtype=float), (4,)).copy()
        self.P0 = np.diag(np.concatenate([p0_w, p0_g]))

        # Wide safety bounds on gamma_hat (unbiased around healthy gamma = 1.0)
        self.gamma_min = float(cfg.get("gamma_min", -0.5))
        self.gamma_max = float(cfg.get("gamma_max", 2.0))

        # CUSUM drift nu and decision threshold h (also accepts 'tau' alias)
        self.nu = float(cfg.get("nu", 0.08))
        self.h = float(cfg.get("h", cfg.get("tau", 1.5)))

        self._I7 = np.eye(7)
        self._H = np.zeros((4, 7), dtype=float)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self.reset()

    def reset(self) -> None:
        self.x = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=float)
        self.P = self.P0.copy()
        self.g = np.zeros(4, dtype=float)

    def _f_omega_from_acc(self, w: np.ndarray, alpha_cmd: np.ndarray) -> np.ndarray:
        """Continuous-time rotational dynamics: w_dot = J^{-1} M_tau (gamma * u) - J^{-1}(w x J w)."""
        p, q, r = w[0], w[1], w[2]
        return np.array([
            alpha_cmd[0] + self.c_x * q * r,
            alpha_cmd[1] + self.c_y * p * r,
            alpha_cmd[2] + self.c_z * p * q,
        ], dtype=float)

    def _jacobian_A(self, w: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Continuous-time 7x7 Jacobian A = df/dx_a."""
        p, q, r = w[0], w[1], w[2]
        A = np.zeros((7, 7), dtype=float)
        A[0, 1] = self.c_x * r
        A[0, 2] = self.c_x * q
        A[1, 0] = self.c_y * r
        A[1, 2] = self.c_y * p
        A[2, 0] = self.c_z * q
        A[2, 1] = self.c_z * p
        A[0:3, 3:7] = self.Jinv_Mtau * u[None, :]
        return A

    def observability_matrix(self, w: np.ndarray, u: np.ndarray, dt: float = 0.01) -> np.ndarray:
        """Two-step discrete local observability matrix [H; H F] in R^{8x7} at (w, u)."""
        u_arr = np.asarray(u, dtype=float)
        A = self._jacobian_A(np.asarray(w, dtype=float), u_arr)
        F = self._I7 + dt * A + (0.5 * dt * dt) * (A @ A)
        H = self._H.copy()
        H[3, 3:7] = u_arr * self.inv_m
        return np.vstack([H, H @ F])

    def update(self, imu_meas: np.ndarray, u: np.ndarray, dt: float):
        t0 = time.perf_counter()
        u_arr = np.clip(np.asarray(u, dtype=float), 0.0, self.u_max)

        w_prev = self.x[:3]
        gamma_prev = self.x[3:7]

        # ---- 1. Predict (RK2 midpoint for w, random walk for gamma) ----
        alpha_cmd = self.Jinv_Mtau @ (gamma_prev * u_arr)
        k1 = self._f_omega_from_acc(w_prev, alpha_cmd)
        k2 = self._f_omega_from_acc(w_prev + 0.5 * dt * k1, alpha_cmd)
        x_pred = np.empty(7, dtype=float)
        x_pred[:3] = w_prev + dt * k2
        x_pred[3:7] = gamma_prev

        A = self._jacobian_A(w_prev, u_arr)
        # Exploit block structure of A: rows 3..6 are zero, so A^2[:3, :] = A[:3, :3] @ A[:3, :]
        F = self._I7.copy()
        F[:3, :] += dt * A[:3, :]
        F[:3, :] += (0.5 * dt * dt) * (A[:3, :3] @ A[:3, :])
        P_pred = F @ self.P @ F.T + self.Q

        # ---- 2. Measurement update (linear H_k(u_k), Joseph form) ----
        H = self._H
        H[3, 3:7] = u_arr * self.inv_m

        innov = np.array([
            imu_meas[3] - x_pred[0],
            imu_meas[4] - x_pred[1],
            imu_meas[5] - x_pred[2],
            imu_meas[2] - float(H[3, 3:7] @ x_pred[3:7]),
        ], dtype=float)
        PHt = P_pred @ H.T                                  # (7, 4)
        S = H @ PHt + self.R                                # (4, 4)
        K = np.linalg.solve(S, PHt.T).T                     # (7, 4)

        x_upd = x_pred + K @ innov
        x_upd[3:7] = np.clip(x_upd[3:7], self.gamma_min, self.gamma_max)
        self.x = x_upd

        IKH = self._I7 - K @ H
        P_new = IKH @ P_pred @ IKH.T + K @ self.R @ K.T
        self.P = 0.5 * (P_new + P_new.T)

        # ---- 3. One-sided CUSUM per motor on e_i = 1 - gamma_hat_i ----
        gamma_hat = self.x[3:7].copy()
        e = 1.0 - gamma_hat
        self.g = np.maximum(0.0, self.g + e - self.nu)

        score = float(np.max(self.g))
        cls = int(np.argmax(self.g)) + 1 if score > self.h else 0

        info = dict(
            gamma_hat=gamma_hat,
            infer_ms=1e3 * (time.perf_counter() - t0),
            raw_stat=self.g.copy(),
        )
        return cls, score, info
