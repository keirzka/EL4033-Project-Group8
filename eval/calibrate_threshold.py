"""Calibrate the residual-threshold detector on healthy calibration seeds (2000-2199), never on evaluation seeds.

Step 1: run healthy episodes with tau=inf to log scores and residual statistics -> sigma.
Step 2: sweep tau offline; pick the smallest tau with FAR (after M-of-N) <= target per minute.
Writes configs/residual_thresh.yaml.
"""
import argparse
import numpy as np
import yaml
from sim.params import QuadParams
from detectors.residual_thresh import ResidualThreshold
from pipeline.run_episode import run_episode
from .alarm_logic import confirm_sequence


def far_per_min(scores, tau, M, N, dt):
    onsets, T = 0, 0.0
    for s in scores:
        c = confirm_sequence((np.asarray(s) > tau).astype(int), M, N)
        onsets += int(np.sum((c != 0) & (np.concatenate([[0], c[:-1]]) == 0)))
        T += len(s) * dt
    return onsets / (T / 60.0)


def calibrate_tau(scores, target, M=3, N=5, dt=0.01):
    cand = np.unique(np.quantile(np.concatenate(scores), np.linspace(0.5, 1.0, 400)))
    for tau in cand:
        if far_per_min(scores, tau, M, N, dt) <= target:
            return float(tau)
    return float(cand[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=180)
    ap.add_argument("--protocol", default="configs/protocol.yaml")
    ap.add_argument("--out", default="configs/residual_thresh.yaml")
    a = ap.parse_args()
    proto = yaml.safe_load(open(a.protocol))
    P = QuadParams()
    lo = proto["seeds"]["calib"][0]
    M, N, dt = proto["alarm"]["M"], proto["alarm"]["N"], proto["dt"]
    L = 3
    raw = []
    for i in range(a.episodes):
        prof = ("hover", "figure8", "aggressive")[i % 3]
        spec = dict(scenario="CAL", profile=prof,
                    maneuver="aggressive" if prof == "aggressive" else "dynamic",
                    seed=lo + i, rep=0, fault_motor=0, severity=1.0,
                    fault_type="none", wind=(i // 3) % 2 == 1, noise_scale=2.5 if (i // 3) % 2 == 1 else 1.0)
        if (i + 1) % 10 == 0 or (i + 1) == a.episodes:
            print(f"kalibrasi {i + 1}/{a.episodes}", flush=True)
        det = ResidualThreshold(P.m, P.J, P.M(), np.ones(4), np.inf, L)
        ep = run_episode(spec, [det])
        raw.append(ep["det"]["residual_thresh"]["raw_stat"][L:])
    sigma = np.std(np.concatenate(raw), axis=0)
    sigma = np.maximum(sigma, 1e-6)
    # scores were logged with sigma=1; rescale: score = max_j |rbar_j / sigma_j|
    scores_scaled = [np.max(np.abs(r / sigma), axis=1) for r in raw]
    tau = calibrate_tau(scores_scaled, proto["far_target_per_min"], M, N, dt)
    cfg = dict(L=L, tau=tau, sigma=[float(s) for s in sigma])
    yaml.safe_dump(cfg, open(a.out, "w"))
    print("wrote", a.out, cfg)


if __name__ == "__main__":
    main()
