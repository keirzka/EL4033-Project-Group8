"""Figures for the report and video. `python -m eval.plots` writes PDFs to results/figures/ for whatever logs exist."""
import argparse
import glob
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from .alarm_logic import confirm_sequence
from .logs import load_episode
from .metrics import episode_metrics, confusion_matrix, tpr_by_gamma
from .tradeoff import sweep
from . import theory

NAMES = {"residual_thresh": "Residual thr.", "ekf_chi2": "EKF+chi2", "aekf_cusum": "AEKF+CUSUM", "cnn1d": "1D-CNN", "lstm": "LSTM"}


def plot_episode_timeline(ep, out_path, M=3, N=5):
    t = ep["t"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.plot(t, np.rad2deg(ep["x"][:, 6]), label="roll")
    ax.plot(t, np.rad2deg(ep["x"][:, 7]), label="pitch")
    ax.axvline(ep["meta"]["t_f"], color="k", ls="--", label="fault")
    for i, (name, d) in enumerate(ep["det"].items()):
        nz = np.nonzero(confirm_sequence(d["pred_class"], M, N))[0]
        if nz.size:
            ax.axvline(t[nz[0]], color=f"C{i + 2}", ls=":", label=f"{NAMES.get(name, name)} alarm")
    ax.set_xlabel("t [s]"); ax.set_ylabel("angle [deg]"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_tradeoff(curves, out_path, theory_curve=None):
    """curves: {detector: sweep() dict}. theory_curve: list of (far_per_min, delay_ms) from eval.theory.cusum_tradeoff."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for det, c in curves.items():
        ok = ~np.isnan(c["delay_median_ms"]) & (c["far_per_min"] > 0)
        ax.plot(c["far_per_min"][ok], c["delay_median_ms"][ok], label=NAMES.get(det, det))
    if theory_curve:
        f, d = zip(*theory_curve)
        ax.plot(f, d, "k--", lw=0.8, label="CUSUM theory")
    ax.set_xscale("log"); ax.set_xlabel("false alarms per minute"); ax.set_ylabel("median delay [ms]")
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_confusion(cms, out_path):
    """cms: {detector: 5x5 array}, rows = true (healthy, m1..m4), cols = predicted."""
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.4), squeeze=False)
    labels = ["H", "1", "2", "3", "4"]
    for ax, (det, cm) in zip(axes[0], cms.items()):
        ax.imshow(cm, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6)
        ax.set_xticks(range(5), labels); ax.set_yticks(range(5), labels)
        ax.set_title(NAMES.get(det, det), fontsize=7); ax.set_xlabel("pred", fontsize=6)
    axes[0][0].set_ylabel("true", fontsize=6)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_tpr_vs_gamma(series, out_path):
    """series: {label: {gamma: tpr}}. Lower gamma = bigger fault."""
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for label, d in series.items():
        g = sorted(d)
        ax.plot(g, [d[x] for x in g], marker="o", ms=3, label=label)
    ax.set_xlabel(r"effectiveness $\gamma$"); ax.set_ylabel("TPR"); ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=6); fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def _load(logs, scenarios):
    eps = []
    for sc in scenarios:
        eps += [load_episode(f) for f in sorted(glob.glob(f"{logs}/{sc}/*/*.npz"))]
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--conf", default="configs")
    a = ap.parse_args()
    proto = yaml.safe_load(open(f"{a.conf}/protocol.yaml"))
    M, N, W = proto["alarm"]["M"], proto["alarm"]["N"], proto["alarm"]["detect_window_s"]
    os.makedirs(a.out, exist_ok=True)
    main_eps = _load(a.logs, ["S2", "S4"])
    if main_eps:
        dets = sorted({d for e in main_eps for d in e["det"]})
        curves = {}
        for det in dets:
            scores = np.concatenate([e["det"][det]["score"] for e in main_eps])
            taus = np.unique(np.quantile(scores, np.linspace(0.3, 0.999, 60)))
            curves[det] = sweep(main_eps, det, taus, M, N, W)
        plot_tradeoff(curves, f"{a.out}/tradeoff.pdf")
        s2 = _load(a.logs, ["S2"])
        plot_confusion({d: confusion_matrix([episode_metrics(e, d, M, N, W) for e in s2]) for d in dets}, f"{a.out}/confusion_s2.pdf")
    tpr_eps = _load(a.logs, ["S2", "S3", "S5"])
    if tpr_eps:
        dets = sorted({d for e in tpr_eps for d in e["det"]})
        series = {}
        for d in dets:
            ms = [episode_metrics(e, d, M, N, W) for e in tpr_eps]
            for wind in (False, True):
                sub = [m for m in ms if m["wind"] == wind]
                if any(m["faulty"] for m in sub):
                    series[f"{NAMES.get(d, d)}{' (wind)' if wind else ''}"] = tpr_by_gamma(sub)
        plot_tpr_vs_gamma(series, f"{a.out}/tpr_vs_gamma.pdf")
    print("wrote figures to", a.out)


if __name__ == "__main__":
    main()
