"""DummyDetector: for testing the harness before real detectors exist."""
import numpy as np


class DummyDetector:
    def __init__(self, name="dummy", fire_after_steps=None, cls=1):
        self.name, self.fire_after, self.cls = name, fire_after_steps, cls
        self.reset()

    def reset(self):
        self.k = 0

    def update(self, imu_meas, u, dt):
        self.k += 1
        fire = self.fire_after is not None and self.k > self.fire_after
        return (self.cls if fire else 0), float(fire), dict(gamma_hat=None, infer_ms=0.0, raw_stat=None)
