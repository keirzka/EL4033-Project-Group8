"""Aggregate logs into per-(scenario, detector) tables: mean +/- std across seed replicates (rep)."""
import argparse
import glob
import os
from collections import defaultdict
import numpy as np
import yaml
from .logs import load_episode
from .metrics import episode_metrics, summarize, timing_stats

KEYS = ["tpr", "delay_median_ms", "delay_p95_ms", "pre_crash_rate", "iso_acc", "far_episode_frac", "far_per_min", "macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="results/logs")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--conf", default="configs")
    a = ap.parse_args()
    proto = yaml.safe_load(open(f"{a.conf}/protocol.yaml"))
    M, N, W = proto["alarm"]["M"], proto["alarm"]["N"], proto["alarm"]["detect_window_s"]
    groups = defaultdict(list)
    eps_all = defaultdict(list)
    for f in sorted(glob.glob(f"{a.logs}/*/*/*.npz")):
        ep = load_episode(f)
        for det in ep["det"]:
            groups[(ep["meta"]["scenario"], det)].append(episode_metrics(ep, det, M, N, W))
            eps_all[det].append(ep)
    os.makedirs(a.out, exist_ok=True)
    rows = ["scenario,detector," + ",".join(f"{k}_mean,{k}_std" for k in KEYS) + ",n_episodes"]
    for (sc, det), ms in sorted(groups.items()):
        per_rep = [summarize([m for m in ms if m["rep"] == r]) for r in sorted({m["rep"] for m in ms})]
        cells = []
        for k in KEYS:
            v = np.array([p[k] for p in per_rep], dtype=float)
            cells += [f"{np.nanmean(v):.4g}", f"{np.nanstd(v):.4g}"]
        rows.append(f"{sc},{det}," + ",".join(cells) + f",{len(ms)}")
    open(f"{a.out}/summary.csv", "w").write("\n".join(rows) + "\n")
    trows = ["detector,mean_ms,p95_ms"]
    for det, eps in eps_all.items():
        t = timing_stats(eps, det, proto["timing"]["skip_first_steps"])
        trows.append(f"{det},{t['mean_ms']:.4g},{t['p95_ms']:.4g}")
    open(f"{a.out}/timing.csv", "w").write("\n".join(trows) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
