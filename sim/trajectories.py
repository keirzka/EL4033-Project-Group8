"""Analytical trajectory reference generators (World ENU).

Covers every flight profile/maneuver named in configs/scenarios.yaml:
  - 'hover'
  - 'figure8' (and alias 'dynamic')
  - 'aggressive'
plus validation/utility profiles:
  - 'step'
  - 'circle'

Each call returns a dict with keys:
  'pos' (3,), 'vel' (3,), 'acc' (3,), 'yaw' (float), 'yaw_rate' (float), 'z' (float).
"""
from typing import Dict, Sequence
import numpy as np


def _smooth_time(t: float, beta: float = 3.0):
    """C^2 smooth ramp-in time warping tau(t) with tau(0)=tau_dot(0)=tau_ddot(0)=0
    and tau_dot(t) -> 1 exponentially for t > 0."""
    if t <= 0.0:
        return 0.0, 0.0, 0.0
    eb = float(np.exp(-beta * t))
    tau = t - (2.0 / beta) + ((2.0 / beta) + t) * eb
    tau_d = 1.0 - (1.0 + beta * t) * eb
    tau_dd = (beta * beta) * t * eb
    return tau, tau_d, tau_dd


def get_reference(
    profile: str,
    t: float,
    z0: float = 1.0,
    step_target: Sequence[float] = (1.0, 1.0, 1.5),
    t_step: float = 0.5,
) -> Dict[str, object]:
    """Return exact analytical reference dictionary at time t (seconds)."""
    prof = profile.strip().lower()
    t = float(t)
    z0 = float(z0)

    if prof == "hover":
        pos = np.array([0.0, 0.0, z0], dtype=float)
        vel = np.zeros(3, dtype=float)
        acc = np.zeros(3, dtype=float)
        yaw = 0.0
        yaw_rate = 0.0

    elif prof == "step":
        if t < t_step:
            pos = np.array([0.0, 0.0, z0], dtype=float)
        else:
            pos = np.asarray(step_target, dtype=float).copy()
        vel = np.zeros(3, dtype=float)
        acc = np.zeros(3, dtype=float)
        yaw = 0.0
        yaw_rate = 0.0

    elif prof == "circle":
        R = 1.5
        w = 1.0
        tau, td, tdd = _smooth_time(t, beta=3.0)
        th = w * tau
        c, s = np.cos(th), np.sin(th)

        p_tau = np.array([R * (1.0 - c), R * s, z0], dtype=float)
        dp_tau = np.array([R * w * s, R * w * c, 0.0], dtype=float)
        ddp_tau = np.array([R * w * w * c, -R * w * w * s, 0.0], dtype=float)

        pos = p_tau
        vel = dp_tau * td
        acc = ddp_tau * (td * td) + dp_tau * tdd
        yaw = 0.0
        yaw_rate = 0.0

    elif prof in ("figure8", "dynamic"):
        ax = 1.5
        ay = 0.75
        w = 1.0
        tau, td, tdd = _smooth_time(t, beta=3.0)
        th = w * tau
        s1, c1 = np.sin(th), np.cos(th)
        s2, c2 = np.sin(2.0 * th), np.cos(2.0 * th)

        p_tau = np.array([ax * s1, ay * s2, z0], dtype=float)
        dp_tau = np.array([ax * w * c1, 2.0 * ay * w * c2, 0.0], dtype=float)
        ddp_tau = np.array([-ax * w * w * s1, -4.0 * ay * w * w * s2, 0.0], dtype=float)

        pos = p_tau
        vel = dp_tau * td
        acc = ddp_tau * (td * td) + dp_tau * tdd
        yaw = 0.0
        yaw_rate = 0.0

    elif prof == "aggressive":
        ax = 1.8
        ay = 0.8
        az = 0.30
        a_yaw = 0.6
        w = 1.2
        tau, td, tdd = _smooth_time(t, beta=3.5)
        th = w * tau
        s1, c1 = np.sin(th), np.cos(th)
        s2, c2 = np.sin(2.0 * th), np.cos(2.0 * th)

        p_tau = np.array([ax * s1, ay * s2, z0 + az * (1.0 - c2)], dtype=float)
        dp_tau = np.array([ax * w * c1, 2.0 * ay * w * c2, 2.0 * az * w * s2], dtype=float)
        ddp_tau = np.array(
            [-ax * w * w * s1, -4.0 * ay * w * w * s2, 4.0 * az * w * w * c2],
            dtype=float,
        )

        pos = p_tau
        vel = dp_tau * td
        acc = ddp_tau * (td * td) + dp_tau * tdd
        yaw = float(a_yaw * s1)
        yaw_rate = float(a_yaw * w * c1 * td)

    else:
        raise ValueError(
            f"Unknown trajectory profile '{profile}'. "
            "Expected one of: hover, step, circle, figure8, dynamic, aggressive."
        )

    return {
        "pos": pos,
        "vel": vel,
        "acc": acc,
        "yaw": float(yaw),
        "yaw_rate": float(yaw_rate),
        "z": float(pos[2]),
    }
