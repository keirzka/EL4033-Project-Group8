"""Calibrate tau on healthy validation seeds (1200-1239) to the common FAR target, then score the model on
held-out validation seeds (1100-1174). Never uses evaluation seeds.
  python -m learning.evaluate learning/weights/*.pt            (add --write to update configs/<model>.yaml)"""
import argparse
import csv
import os
import numpy as np
import torch
import yaml
from eval.calibrate_threshold import calibrate_tau, far_per_min
from eval.metrics import episode_metrics, summarize
from .data import generate
from .models import MODELS

COLS = ["tpr", "delay_median_ms", "delay_p95_ms", "iso_acc", "far_per_min", "macro_f1"]


def probabilities(ck, net, ep):
    """Batched version of the streaming wrapper (first W-1 steps: healthy)."""
    W, T = ck["window"], len(ep["t"])
    p = np.zeros((T, 5))
    p[:, 0] = 1
    if T >= W:
        f = torch.from_numpy((ep["features"][:, ck["cols"]] - ck["mean"].numpy()) / ck["std"].numpy())
        with torch.inference_mode():
            p[W - 1:] = torch.softmax(net(f.unfold(0, W, 1).transpose(1, 2)).double(), 1).numpy()
    return p


def evaluate(path, far, test, proto):
    ck = torch.load(path, weights_only=True)
    net = MODELS[ck["model"]](n_in=len(ck["cols"]))
    net.load_state_dict(ck["state"])
    net.eval()
    M, N, dt = proto["alarm"]["M"], proto["alarm"]["N"], proto["dt"]
    target = proto["far_target_per_min"]
    scores = [probabilities(ck, net, e)[:, 1:].sum(1) for e in far]
    tau = calibrate_tau(scores, target, M, N, dt)
    for ep in test:
        p = probabilities(ck, net, ep)
        cls = np.where(p[:, 1:].sum(1) > tau, p[:, 1:].argmax(1) + 1, 0)
        ep["det"] = {"m": {"pred_class": cls}}
    s = summarize([episode_metrics(e, "m", M, N, proto["alarm"]["detect_window_s"]) for e in test])
    return dict(run=os.path.basename(path)[:-3], tau=tau, far_calib=far_per_min(scores, tau, M, N, dt),
                params=sum(q.numel() for q in net.parameters()), epochs=ck["epochs"], **{k: s[k] for k in COLS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--out", default="learning/results_val.csv")
    a = ap.parse_args()
    torch.set_num_threads(1)
    proto = yaml.safe_load(open("configs/protocol.yaml"))
    far, test = generate("far"), generate("test")
    rows = [evaluate(w, far, test, proto) for w in a.weights]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if a.write:
        for r, path in zip(rows, a.weights):
            if r["run"].endswith("_s0"):
                name = r["run"][:-3]
                yaml.safe_dump(dict(weights=path, tau=float(r["tau"])), open(f"configs/{name}.yaml", "w"))


if __name__ == "__main__":
    main()
