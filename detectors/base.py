"""Detector contract (frozen). Every detector implements:

    reset() -> None
    update(imu_meas, u, dt) -> (pred_class, score, info)

imu_meas = [ax, ay, az, p, q, r] sampled at 100 Hz, measured at the end of the step in which `u` was applied.
u        = [u1..u4] motor commands (N) applied during that same step.
dt       = 0.01
pred_class: 0 healthy, 1..4 faulty motor (Motor 1=FR, 2=FL, 3=BL, 4=BR)
info: dict with keys gamma_hat (array(4) or None), infer_ms (float; the pipeline overwrites it with its
      own perf_counter measurement), raw_stat (array or None; optional, logged if fixed-size)
"""
from typing import Protocol, Tuple
import numpy as np


class Detector(Protocol):
    name: str

    def reset(self) -> None: ...

    def update(self, imu_meas: np.ndarray, u: np.ndarray, dt: float) -> Tuple[int, float, dict]: ...
