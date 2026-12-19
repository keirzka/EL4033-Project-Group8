"""Motor Loss of Effectiveness (LOE) fault schedules matching pipeline/run_episode.py."""
from typing import Mapping
import numpy as np


def fault_gamma(
    t: float,
    motor: int = 0,
    severity: float = 1.0,
    t_f: float = float("inf"),
    fault_type: str = "step",
    ramp_s: float = 0.0,
) -> np.ndarray:
    """Return 4-motor effectiveness vector gamma in [0, 1]^4 at time t.

    Parameters
    ----------
    t : float
        Current simulation time (s).
    motor : int
        Faulty motor index in {1, 2, 3, 4}, or 0 for healthy.
    severity : float
        Target post-fault effectiveness gamma in [0, 1] (0 = total failure, 1 = healthy).
    t_f : float
        Fault onset time (s). If NaN or t < t_f, returns ones(4).
    fault_type : str
        'none', 'step', or 'ramp' (linear ramp from 1.0 to severity over ramp_s).
    ramp_s : float
        Ramp duration (s) when fault_type == 'ramp'.
    """
    g = np.ones(4, dtype=float)
    if motor == 0 or fault_type == "none" or np.isnan(t_f) or t < t_f:
        return g
    if motor not in (1, 2, 3, 4):
        raise ValueError(f"motor must be in {{0, 1, 2, 3, 4}}, got {motor}")

    sev = float(np.clip(severity, 0.0, 1.0))
    if fault_type == "step":
        g[motor - 1] = sev
    elif fault_type == "ramp":
        if ramp_s <= 0.0:
            g[motor - 1] = sev
        else:
            alpha = min(1.0, max(0.0, (t - t_f) / float(ramp_s)))
            g[motor - 1] = 1.0 - alpha * (1.0 - sev)
    else:
        raise ValueError(f"Unknown fault_type '{fault_type}'; expected 'none', 'step', or 'ramp'")
    return g


def fault_gamma_from_spec(spec: Mapping, t: float, t_f: float) -> np.ndarray:
    """Convenience wrapper matching pipeline.run_episode.make_gamma(spec, t, t_f)."""
    return fault_gamma(
        t=t,
        motor=int(spec["fault_motor"]),
        severity=float(spec["severity"]),
        t_f=t_f,
        fault_type=str(spec["fault_type"]),
        ramp_s=float(spec.get("ramp_s", 0.0)),
    )
