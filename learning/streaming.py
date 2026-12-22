"""Streaming inference wrappers (R4). update() keeps a W-step buffer, standardizes with the training
statistics and returns the RAW per-step class (M-of-N confirmation is done by eval/alarm_logic.py).
score = 1 - P(healthy); pred_class != 0 only if score > tau."""
import os
import time
from collections import deque
import numpy as np


class _Streaming:
    def __init__(self, cfg=None, weights=None, tau=None):
        import torch
        from .models import MODELS
        cfg = cfg or {}
        weights = weights or cfg["weights"]
        if not os.path.exists(weights):
            raise FileNotFoundError(weights)
        torch.set_num_threads(1)
        ck = torch.load(weights, weights_only=True)
        assert ck["model"] == self.name, f"{weights} holds a {ck['model']} model"
        self.torch, self.W, self.cols = torch, ck["window"], ck["cols"]
        self.mean, self.std = ck["mean"].numpy(), ck["std"].numpy()
        self.net = MODELS[self.name](n_in=len(self.cols))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.tau = cfg.get("tau", 0.5) if tau is None else tau
        self.reset()

    def reset(self):
        self.buf = deque(maxlen=self.W)

    def update(self, imu_meas, u, dt):
        t0 = time.perf_counter()
        f = np.concatenate([imu_meas, u]).astype(np.float32)[self.cols]
        self.buf.append((f - self.mean) / self.std)
        cls, score, prob = 0, 0.0, None
        if len(self.buf) == self.W:
            with self.torch.inference_mode():
                x = self.torch.from_numpy(np.stack(self.buf))[None]
                prob = self.torch.softmax(self.net(x)[0].double(), 0).numpy()
            score = float(prob[1:].sum())
            if score > self.tau:
                cls = int(np.argmax(prob[1:])) + 1
        info = dict(gamma_hat=None, infer_ms=1e3 * (time.perf_counter() - t0), raw_stat=None)
        return cls, score, info


class CNN1DDetector(_Streaming):
    name = "cnn1d"


class LSTMDetector(_Streaming):
    name = "lstm"
