"""Nominal 3-state body-frame EKF + chi-square innovation test (owner: R3).

State:       x = [p, q, r]^T  (body angular rates, assuming all motors healthy gamma = 1, no lag, no wind)
Measurement: y = [p, q, r, a_z]^T  where nominal a_z = (1/m) * sum(u_i)
Detection:   sliding-window chi-square (NIS) statistic T_k = sum_{j=k-L+1}^k r_j^T S_j^{-1} r_j > tau
Isolation:   whitened residual-direction projection (one-sided matched-filter / GLR score per motor)
"""
from collections import deque
import time
import numpy as np


class EKFChi2:
    name = "ekf_chi2"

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
        self.Jinv_Mtau = self.J_inv[:, None] * self.M_tau   # (3, 4) angular accel per unit thrust

        # Filter noise covariances and detector parameters
        q_w = cfg.get("q_omega", [1.0e-3, 1.0e-3, 1.0e-3])
        self.Q = np.diag(np.broadcast_to(np.asarray(q_w, dtype=float), (3,)).copy())

        r_w = cfg.get("r_gyro", [1.0e-4, 1.0e-4, 1.0e-4])
        r_w_arr = np.broadcast_to(np.asarray(r_w, dtype=float), (3,)).copy()
        r_az = float(cfg.get("r_az", 1.0e-1))
        self.R = np.diag(np.concatenate([r_w_arr, [r_az]]))
        self.R_w = self.R[:3, :3]
        self.r_az = r_az
        self.inv_r_az = 1.0 / r_az
        self.inv_sqrt_r_az = 1.0 / np.sqrt(r_az)

        p0_w = cfg.get("p0_omega", [1.0e-2, 1.0e-2, 1.0e-2])
        self.P0 = np.diag(np.broadcast_to(np.asarray(p0_w, dtype=float), (3,)).copy())

        self.window = max(1, int(cfg.get("window", 1)))
        self.tau = float(cfg.get("tau", 20.0))

        self.H = np.zeros((4, 3), dtype=float)
        self.H[:3, :3] = np.eye(3)
        self._I3 = np.eye(3)
        self.reset()

    def reset(self) -> None:
        self.w = np.zeros(3, dtype=float)
        self.P = self.P0.copy()
        self._nis_buf = deque(maxlen=self.window)
        self._num_buf = deque(maxlen=self.window)
        self._den_buf = deque(maxlen=self.window)

    def _f_omega_from_acc(self, w: np.ndarray, alpha_cmd: np.ndarray) -> np.ndarray:
        """Continuous-time nominal rotational dynamics: w_dot = J^{-1} M_tau u - J^{-1}(w x J w)."""
        p, q, r = w[0], w[1], w[2]
        return np.array([
            alpha_cmd[0] + self.c_x * q * r,
            alpha_cmd[1] + self.c_y * p * r,
            alpha_cmd[2] + self.c_z * p * q,
        ], dtype=float)

    def _A_omega(self, w: np.ndarray) -> np.ndarray:
        """Continuous-time Jacobian df_omega / dw."""
        p, q, r = w[0], w[1], w[2]
        return np.array([
            [0.0, self.c_x * r, self.c_x * q],
            [self.c_y * r, 0.0, self.c_y * p],
            [self.c_z * q, self.c_z * p, 0.0],
        ], dtype=float)

    def update(self, imu_meas: np.ndarray, u: np.ndarray, dt: float):
        t0 = time.perf_counter()
        u_arr = np.clip(np.asarray(u, dtype=float), 0.0, self.u_max)

        # ---- 1. Predict (RK2 midpoint for w, 2nd-order Taylor for F) ----
        alpha_cmd = self.Jinv_Mtau @ u_arr
        k1 = self._f_omega_from_acc(self.w, alpha_cmd)
        k2 = self._f_omega_from_acc(self.w + 0.5 * dt * k1, alpha_cmd)
        w_pred = self.w + dt * k2

        A = self._A_omega(self.w)
        F = self._I3 + dt * A + (0.5 * dt * dt) * (A @ A)
        P_pred = F @ self.P @ F.T + self.Q

        # ---- 2. Innovation on y = [p, q, r, a_z]^T ----
        r_w = np.array([imu_meas[3] - w_pred[0], imu_meas[4] - w_pred[1], imu_meas[5] - w_pred[2]], dtype=float)
        r_az = float(imu_meas[2]) - float(u_arr.sum()) * self.inv_m

        S_w = P_pred + self.R_w
        # Solve S_w @ [S_w_inv_r, K_w^T, S_w_inv_Gw] in one batched 3x8 linear solve
        G_w = (dt * self.Jinv_Mtau) * u_arr[None, :]        # (3, 4)
        rhs = np.empty((3, 8), dtype=float)
        rhs[:, 0] = r_w
        rhs[:, 1:4] = P_pred
        rhs[:, 4:8] = G_w
        sol = np.linalg.solve(S_w, rhs)
        S_w_inv_r = sol[:, 0]
        K_w = sol[:, 1:4].T
        S_w_inv_Gw = sol[:, 4:8]

        r_az_inv = r_az * self.inv_r_az
        nis = float(r_w @ S_w_inv_r + r_az * r_az_inv)

        # ---- 3. Update (Joseph form on 3x3 gyro block) ----
        self.w = w_pred + K_w @ r_w
        IK = self._I3 - K_w
        P_new = IK @ P_pred @ IK.T + K_w @ self.R_w @ K_w.T
        self.P = 0.5 * (P_new + P_new.T)

        # ---- 4. Fault signature projection for isolation ----
        G_az = u_arr * self.inv_m
        num_step = -(G_w * S_w_inv_r[:, None]).sum(axis=0) - G_az * r_az_inv
        den_step = (G_w * S_w_inv_Gw).sum(axis=0) + (G_az * G_az) * self.inv_r_az

        self._nis_buf.append(nis)
        self._num_buf.append(num_step)
        self._den_buf.append(den_step)

        score = float(sum(self._nis_buf))
        cls = 0
        if score > self.tau:
            num = np.sum(self._num_buf, axis=0)
            den = np.sum(self._den_buf, axis=0)
            proj = num / np.sqrt(np.maximum(den, 1e-12))
            cls = int(np.argmax(proj)) + 1

        # Diagonal-normalized innovation (4,) as lightweight fixed-size raw_stat
        z = np.array([
            r_w[0] / np.sqrt(S_w[0, 0]),
            r_w[1] / np.sqrt(S_w[1, 1]),
            r_w[2] / np.sqrt(S_w[2, 2]),
            r_az * self.inv_sqrt_r_az,
        ], dtype=float)

        info = dict(
            gamma_hat=None,
            infer_ms=1e3 * (time.perf_counter() - t0),
            raw_stat=z,
        )
        return cls, score, info
