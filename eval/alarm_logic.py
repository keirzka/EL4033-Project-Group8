"""Shared alarm confirmation (M-of-N), used identically for every detector."""
from collections import Counter, deque
import numpy as np


class AlarmFilter:
    def __init__(self, M=3, N=5):
        self.M, self.N = M, N
        self.reset()

    def reset(self):
        self.buf = deque(maxlen=self.N)

    def update(self, c):
        self.buf.append(int(c))
        nz = [x for x in self.buf if x != 0]
        if len(nz) >= self.M:
            return Counter(nz).most_common(1)[0][0]
        return 0


def confirm_sequence(pred, M=3, N=5):
    f = AlarmFilter(M, N)
    return np.array([f.update(c) for c in pred], dtype=int)
