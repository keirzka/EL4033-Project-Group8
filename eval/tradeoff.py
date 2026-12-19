"""Threshold sweep on logged scores: FAR vs delay vs TPR for one detector (detection only; class is ignored).

Requires the detector's `score` to be a statistic for which "alarm  <=>  score > threshold" (document in docs/protocol.md).
FAR uses healthy episodes plus the pre-fault segment of faulty episodes.
"""
import numpy as np
from .alarm_logic import confirm_sequence


def _onsets(c):
    return int(np.sum((c != 0) & (np.concatenate([[0], c[:-1]]) == 0)))


def sweep(eps, det, taus, M=3, N=5, window_s=1.5):
    out = dict(tau=[], far_per_min=[], tpr=[], delay_median_ms=[])
    for tau in taus:
        onsets, T, delays, nf, nd = 0, 0.0, [], 0, 0
        for ep in eps:
            t = ep["t"]
            dt = float(t[1] - t[0])
            c = confirm_sequence((np.asarray(ep["det"][det]["score"]) > tau).astype(int), M, N)
            tf = ep["meta"]["t_f"]
            if ep["meta"]["fault_motor"] == 0:
                onsets += _onsets(c); T += len(t) * dt
                continue
            pre = t < tf
            onsets += _onsets(c[pre]); T += pre.sum() * dt
            nf += 1
            kf = int(np.searchsorted(t, tf))
            nz = np.nonzero(c[kf:])[0]
            if nz.size and t[kf + nz[0]] - tf <= window_s:
                nd += 1; delays.append((t[kf + nz[0]] - tf) * 1000)
        out["tau"].append(float(tau))
        out["far_per_min"].append(onsets / (T / 60.0) if T > 0 else np.nan)
        out["tpr"].append(nd / nf if nf else np.nan)
        out["delay_median_ms"].append(float(np.median(delays)) if delays else np.nan)
    return {k: np.asarray(v) for k, v in out.items()}
