"""World-ENU Wind Model: exact discrete-time Ornstein-Uhlenbeck turbulence + raised-cosine gusts."""
from typing import Iterable, Mapping, Optional, Sequence, Union
import numpy as np


class WindModel:
    """3D World-ENU wind disturbance generator.

    Combines:
      1. Exact discrete-time Ornstein-Uhlenbeck (OU) turbulence:
           alpha = exp(-dt / tau)
           w_ou[k+1] = mean + alpha * (w_ou[k] - mean) + sigma * sqrt(1 - alpha^2) * eps_k
      2. Optional raised-cosine gust pulses:
           w_gust(t) = 0.5 * amp * (1 - cos(2*pi * (t - t_start) / duration))
           for t_start <= t <= t_start + duration.
    """

    def __init__(
        self,
        enabled: bool = True,
        tau: float = 1.5,
        sigma: Union[float, Sequence[float]] = (1.2, 1.2, 0.4),
        mean: Optional[Sequence[float]] = None,
        gusts: Optional[Iterable[Mapping]] = None,
        seed: int = 0,
    ):
        self.enabled = bool(enabled)
        self.tau = float(tau)
        if np.ndim(sigma) == 0:
            self.sigma = np.full(3, float(sigma), dtype=float)
        else:
            self.sigma = np.asarray(sigma, dtype=float)
            if self.sigma.shape != (3,):
                raise ValueError(f"sigma must be scalar or length-3, got shape {self.sigma.shape}")
        self.mean = np.zeros(3, dtype=float) if mean is None else np.asarray(mean, dtype=float)
        if self.mean.shape != (3,):
            raise ValueError(f"mean must be length-3, got shape {self.mean.shape}")

        self.gusts = []
        if gusts is not None:
            for g in gusts:
                self.gusts.append({
                    "t_start": float(g["t_start"]),
                    "duration": float(g["duration"]),
                    "amp": np.asarray(g["amp"], dtype=float),
                })

        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.w_ou = self.mean.copy()
        self.t = 0.0
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset OU state to mean wind and internal clock to zero."""
        if seed is not None:
            self.seed = int(seed)
            self.rng = np.random.default_rng(self.seed)
        self.w_ou = self.mean.copy()
        self.t = 0.0

    def _gust_at(self, t: float) -> np.ndarray:
        """Evaluate sum of active raised-cosine gust pulses at time t."""
        w_g = np.zeros(3, dtype=float)
        for g in self.gusts:
            t0 = g["t_start"]
            dur = g["duration"]
            if dur > 0.0 and t0 <= t <= t0 + dur:
                phase = 2.0 * np.pi * (t - t0) / dur
                w_g += 0.5 * g["amp"] * (1.0 - np.cos(phase))
        return w_g

    def step(self, dt: float, t: Optional[float] = None) -> np.ndarray:
        """Advance wind model by dt and return World-ENU wind velocity vector (m/s)."""
        if not self.enabled:
            self.t = (self.t + dt) if t is None else float(t)
            return np.zeros(3, dtype=float)

        t_eval = self.t if t is None else float(t)
        self.t = t_eval + dt

        if self.tau > 0.0:
            alpha = float(np.exp(-dt / self.tau))
            noise_std = self.sigma * np.sqrt(max(0.0, 1.0 - alpha * alpha))
        else:
            alpha = 0.0
            noise_std = self.sigma

        eps = self.rng.normal(0.0, 1.0, 3)
        self.w_ou = self.mean + alpha * (self.w_ou - self.mean) + noise_std * eps
        return self.w_ou + self._gust_at(t_eval)
