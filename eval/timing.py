"""CPU inference-time measurement by REPLAYING logged inputs through each detector, single thread, no contention.

python -m eval.timing --logs results/logs/S2 --n 10 --detectors residual_thresh,aekf_cusum,cnn1d,lstm
"""
import argparse
import glob
import time
import numpy as np
import yaml
from detectors import registry
from .logs import load_episode


def replay(det, ep, dt=0.01):
    det.reset()
    ms = []
    for imu, u in zip(ep["imu"], ep["u"]):
        t0 = time.perf_counter()
        det.update(imu, u, dt)
        ms.append(1e3 * (time.perf_counter() - t0))
    return np.asarray(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/logs/S2")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--detectors", default=",".join(registry.ALL))
    ap.add_argument("--conf", default="configs")
    ap.add_argument("--out", default="results/tables/timing_replay.csv")
    a = ap.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    proto = yaml.safe_load(open(f"{a.conf}/protocol.yaml"))
    skip, budget = proto["timing"]["skip_first_steps"], proto["timing"]["realtime_budget_ms"]
    files = sorted(glob.glob(f"{a.logs}/*/*.npz"))[: a.n]
    eps = [load_episode(f) for f in files]
    rows = ["detector,mean_ms,p95_ms,within_budget"]
    for det in registry.build_available(a.detectors.split(","), root=a.conf):
        v = np.concatenate([replay(det, ep)[skip:] for ep in eps])
        rows.append(f"{det.name},{v.mean():.4g},{np.percentile(v, 95):.4g},{np.percentile(v, 95) < budget}")
    open(a.out, "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
