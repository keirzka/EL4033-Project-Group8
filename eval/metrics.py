"""Metric definitions (see docs/protocol.md). All take episode dicts from eval.logs / pipeline.run_episode."""
import numpy as np
from .alarm_logic import confirm_sequence

CLASSES = [0, 1, 2, 3, 4]


def _onsets(c):
    prev = np.concatenate([[0], c[:-1]])
    return int(np.sum((c != 0) & (prev == 0)))


def episode_metrics(ep, det, M=3, N=5, window_s=1.5):
    meta, t = ep["meta"], ep["t"]
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.01
    c = confirm_sequence(ep["det"][det]["pred_class"], M, N)
    tf, motor = meta["t_f"], meta["fault_motor"]
    faulty = motor > 0
    pre = (t < tf) if faulty else np.ones(len(t), dtype=bool)
    out = dict(faulty=faulty, rep=meta.get("rep", 0), scenario=meta["scenario"], true=int(motor),
               severity=meta["severity"], wind=bool(meta["wind"]), fault_type=meta["fault_type"],
               fa_onsets=_onsets(c[pre]), pre_time_s=float(pre.sum() * dt), detected=False,
               delay_ms=np.nan, correct=False, pre_crash=False, carryover=False, pred=0)
    out["fa_any"] = out["fa_onsets"] > 0
    if faulty:
        kf = int(np.searchsorted(t, tf))
        nz = np.nonzero(c[kf:])[0]
        if nz.size and t[kf + nz[0]] - tf <= window_s:
            k = kf + nz[0]
            out.update(detected=True, delay_ms=float((t[k] - tf) * 1000), pred=int(c[k]),
                       correct=bool(c[k] == motor), carryover=bool(kf > 0 and c[kf - 1] != 0))
            limit = np.nanmin([ep["t_crash"], ep["t_tilt60"]]) if not (
                np.isnan(ep["t_crash"]) and np.isnan(ep["t_tilt60"])) else np.inf
            out["pre_crash"] = bool(t[k] < limit)
    else:
        nz = np.nonzero(c)[0]
        out["pred"] = int(c[nz[0]]) if nz.size else 0
    return out


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def confusion_matrix(eps):
    cm = np.zeros((5, 5), dtype=int)
    for e in eps:
        cm[e["true"], e["pred"]] += 1
    return cm


def macro_f1(cm):
    f1 = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp, fn = cm[:, i].sum() - tp, cm[i, :].sum() - tp
        if tp + fp + fn == 0:
            continue
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1)) if f1 else float("nan")


def summarize(eps):
    faulty = [e for e in eps if e["faulty"]]
    det = [e for e in faulty if e["detected"]]
    delays = np.array([e["delay_ms"] for e in det])
    pre_t = sum(e["pre_time_s"] for e in eps)
    cm = confusion_matrix(eps)
    return dict(
        n_faulty=len(faulty), n_total=len(eps),
        tpr=len(det) / len(faulty) if faulty else np.nan,
        delay_median_ms=float(np.median(delays)) if delays.size else np.nan,
        delay_p95_ms=float(np.percentile(delays, 95)) if delays.size else np.nan,
        pre_crash_rate=sum(e["pre_crash"] for e in faulty) / len(faulty) if faulty else np.nan,
        iso_acc=sum(e["correct"] for e in det) / len(det) if det else np.nan,
        far_episode_frac=sum(e["fa_any"] for e in eps) / len(eps) if eps else np.nan,
        far_per_min=sum(e["fa_onsets"] for e in eps) / (pre_t / 60.0) if pre_t > 0 else np.nan,
        macro_f1=macro_f1(cm),
    )


def timing_stats(episodes, det, skip=50):
    v = np.concatenate([e["det"][det]["infer_ms"][skip:] for e in episodes if len(e["det"][det]["infer_ms"]) > skip])
    return dict(mean_ms=float(v.mean()), p95_ms=float(np.percentile(v, 95))) if v.size else dict(mean_ms=np.nan, p95_ms=np.nan)


def tpr_by_gamma(ms, fault_type="step"):
    """{gamma: TPR} over faulty episodes of one fault type."""
    out = {}
    for g in sorted({m["severity"] for m in ms if m["faulty"] and m["fault_type"] == fault_type}):
        sel = [m for m in ms if m["faulty"] and m["fault_type"] == fault_type and m["severity"] == g]
        out[g] = sum(m["detected"] for m in sel) / len(sel)
    return out
