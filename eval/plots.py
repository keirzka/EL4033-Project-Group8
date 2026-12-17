"""Figures. plot_episode_timeline is implemented (useful for the video); the rest are TODO (owner: R2)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .alarm_logic import confirm_sequence


def plot_episode_timeline(ep, out_path, M=3, N=5):
    t = ep["t"]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(t, np.rad2deg(ep["x"][:, 6]), label="roll")
    ax.plot(t, np.rad2deg(ep["x"][:, 7]), label="pitch")
    ax.axvline(ep["meta"]["t_f"], color="k", ls="--", label="fault")
    for i, (name, d) in enumerate(ep["det"].items()):
        c = confirm_sequence(d["pred_class"], M, N)
        nz = np.nonzero(c)[0]
        if nz.size:
            ax.axvline(t[nz[0]], color=f"C{i + 2}", ls=":", label=f"{name} alarm")
    ax.set_xlabel("t [s]"); ax.set_ylabel("angle [deg]"); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def plot_tradeoff(*args, **kwargs):
    raise NotImplementedError("TODO R2: FAR-vs-delay curves (all detectors) + CUSUM ARL theory curve")


def plot_confusion(*args, **kwargs):
    raise NotImplementedError("TODO R2: 5x5 confusion matrices from eval.metrics.confusion_matrix")


def plot_tpr_vs_gamma(*args, **kwargs):
    raise NotImplementedError("TODO R2: TPR vs gamma per detector, without and with wind (also for R5 Analysis)")


if __name__ == "__main__":
    print("No default figures yet; see TODO functions.")
