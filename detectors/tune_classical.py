"""Validation calibration, EKF vs AEKF comparison, and Q_gamma ablation (owner: R3).

Strictly uses validation seeds inside protocol.yaml seeds.val (1000-1999):
  - 1300-1339: 40 healthy aggressive + wind + 2.5x noise episodes (FAR calibration to <= 1.0/min)
  - 1400-1431: 32 nominal multi-severity step-fault episodes (hover/figure8 x 4 motors x {0, 0.25, 0.5, 0.7})
  - 1500-1515: 16 windy robustness step-fault episodes (hover/figure8 x 4 motors x {0, 0.5}, wind + 2.5x noise)
  - 1600-1615: 16 mild windy step-fault episodes (gamma=0.70, wind + 2.5x noise)
  - 1700-1731: 32 held-out healthy aggressive + wind + 2.5x noise episodes (FAR verification)

Evaluation seeds (10000+) and OOD fault types (gamma=0.80, ramp) are never touched.

Run:
    python -m detectors.tune_classical [--write] [--out-csv detectors/results_r3_ablation.csv]
"""
import argparse
import csv
import numpy as np
import yaml
from sim.params import QuadParams
from pipeline.run_episode import run_episode
from detectors.ekf_chi2 import EKFChi2
from detectors.aekf_cusum import AEKFCUSUM
from eval.calibrate_threshold import calibrate_tau, far_per_min
from eval.metrics import episode_metrics, summarize


Q_GAMMA_GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)

DEFAULT_EKF_BASE = dict(
    q_omega=[1e-3, 1e-3, 1e-3],
    r_gyro=[1e-4, 1e-4, 1e-4],
    r_az=0.16,
    p0_omega=[1e-2, 1e-2, 1e-2],
    window=1,
)

DEFAULT_AEKF_BASE = dict(
    q_omega=[1e-3, 1e-3, 1e-3],
    q_gamma=[3e-3, 3e-3, 3e-3, 3e-3],
    r_gyro=[2e-4, 2e-4, 2e-4],
    r_az=0.16,
    p0_omega=[1e-2, 1e-2, 1e-2],
    p0_gamma=[1e-2, 1e-2, 1e-2, 1e-2],
    gamma_min=-0.5,
    gamma_max=2.0,
    nu=0.08,
)


def _assert_val_seed(seed, proto):
    lo, hi = proto["seeds"]["val"]
    assert lo <= seed <= hi, f"Seed {seed} outside validation range [{lo}, {hi}]"


def generate_validation_sets(proto):
    """Generate closed-loop validation rollouts strictly within seeds.val (1000-1999)."""
    buckets = {"far_cal": [], "far_ho": [], "val_s2": [], "val_s3": [], "val_s3m": []}

    for i in range(40):
        s = 1300 + i
        _assert_val_seed(s, proto)
        spec = dict(scenario="VAL_FAR_CAL", profile=("hover", "figure8")[i % 2], seed=s, rep=i % 2,
                    fault_motor=0, severity=1.0, fault_type="none",
                    wind=True, noise_scale=2.5, maneuver="aggressive")
        buckets["far_cal"].append(run_episode(spec, []))

    for i in range(32):
        s = 1700 + i
        _assert_val_seed(s, proto)
        spec = dict(scenario="VAL_FAR_HO", profile=("hover", "figure8")[i % 2], seed=s, rep=i % 2,
                    fault_motor=0, severity=1.0, fault_type="none",
                    wind=True, noise_scale=2.5, maneuver="aggressive")
        buckets["far_ho"].append(run_episode(spec, []))

    idx = 0
    for prof in ("hover", "figure8"):
        for m in (1, 2, 3, 4):
            for sev in (0.0, 0.25, 0.5, 0.7):
                s = 1400 + idx
                _assert_val_seed(s, proto)
                spec = dict(scenario="VAL_S2", profile=prof, seed=s, rep=0,
                            fault_motor=m, severity=sev, fault_type="step",
                            wind=False, noise_scale=1.0, maneuver="dynamic")
                buckets["val_s2"].append(run_episode(spec, []))
                idx += 1

    idx = 0
    for prof in ("hover", "figure8"):
        for m in (1, 2, 3, 4):
            for sev in (0.0, 0.5):
                s = 1500 + idx
                _assert_val_seed(s, proto)
                spec = dict(scenario="VAL_S3", profile=prof, seed=s, rep=0,
                            fault_motor=m, severity=sev, fault_type="step",
                            wind=True, noise_scale=2.5, maneuver="dynamic")
                buckets["val_s3"].append(run_episode(spec, []))
                idx += 1

    idx = 0
    for prof in ("hover", "figure8"):
        for m in (1, 2, 3, 4):
            for rep in (0, 1):
                s = 1600 + idx
                _assert_val_seed(s, proto)
                spec = dict(scenario="VAL_S3M", profile=prof, seed=s, rep=rep,
                            fault_motor=m, severity=0.7, fault_type="step",
                            wind=True, noise_scale=2.5, maneuver="dynamic")
                buckets["val_s3m"].append(run_episode(spec, []))
                idx += 1

    return buckets


def _replay(det, ep, dt=0.01):
    det.reset()
    n = len(ep["t"])
    cls = np.zeros(n, dtype=int)
    score = np.zeros(n, dtype=float)
    gh = np.full((n, 4), np.nan, dtype=float)
    for k in range(n):
        c, s, info = det.update(ep["imu"][k], ep["u"][k], dt)
        cls[k] = c
        score[k] = s
        if info["gamma_hat"] is not None:
            gh[k] = info["gamma_hat"]
    return cls, score, gh


def evaluate_detector(det, attr, buckets, proto):
    M, N, W, dt = proto["alarm"]["M"], proto["alarm"]["N"], proto["alarm"]["detect_window_s"], proto["dt"]
    target = proto["far_target_per_min"]

    setattr(det, attr, float("inf"))
    cal_scores, e_agg = [], []
    for ep in buckets["far_cal"]:
        _, sc, gh = _replay(det, ep, dt)
        cal_scores.append(sc)
        if not np.isnan(gh[0, 0]):
            e_agg.append(1.0 - gh[50:])

    thresh = calibrate_tau(cal_scores, target, M, N, dt)
    setattr(det, attr, thresh)
    far_cal = far_per_min(cal_scores, thresh, M, N, dt)

    ho_scores = [_replay(det, ep, dt)[1] for ep in buckets["far_ho"]]
    far_ho = far_per_min(ho_scores, thresh, M, N, dt)

    e_nom, post_err = [], []
    def _score_bucket(eps, collect_stats=False):
        ms = []
        for ep in eps:
            cls, sc, gh = _replay(det, ep, dt)
            if collect_stats and not np.isnan(gh[0, 0]):
                kf = int(np.searchsorted(ep["t"], ep["meta"]["t_f"]))
                if kf > 50:
                    e_nom.append(1.0 - gh[50:kf])
                k1, k2 = min(len(ep["t"]), kf + 15), min(len(ep["t"]), kf + 50)
                if k2 > k1:
                    post_err.append(gh[k1:k2] - ep["gamma_true"][k1:k2])
            ms.append(episode_metrics(dict(ep, det={"d": {"pred_class": cls, "score": sc}}), "d", M, N, W))
        return summarize(ms)

    s2 = _score_bucket(buckets["val_s2"], collect_stats=True)
    s3 = _score_bucket(buckets["val_s3"])
    s3m = _score_bucket(buckets["val_s3m"])

    return dict(
        threshold=float(thresh),
        far_cal=float(far_cal),
        far_ho=float(far_ho),
        sigma_e_nom=float(np.std(np.concatenate(e_nom))) if e_nom else float("nan"),
        sigma_e_agg=float(np.std(np.concatenate(e_agg))) if e_agg else float("nan"),
        gamma_rmse=float(np.sqrt(np.mean(np.concatenate(post_err) ** 2))) if post_err else float("nan"),
        s2=s2, s3=s3, s3m=s3m,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/protocol.yaml")
    ap.add_argument("--write", action="store_true", help="Write calibrated configs/ekf_chi2.yaml and configs/aekf_cusum.yaml")
    ap.add_argument("--out-csv", default=None, help="Optional CSV path for Q_gamma ablation table")
    a = ap.parse_args()

    proto = yaml.safe_load(open(a.protocol))
    P = QuadParams()
    buckets = generate_validation_sets(proto)

    # 1. Calibrate EKF + chi2
    ekf_det = EKFChi2(P, dict(DEFAULT_EKF_BASE, tau=1e18))
    ekf_res = evaluate_detector(ekf_det, "tau", buckets, proto)
    print(f"[EKF+chi2] tau={ekf_res['threshold']:.4f} FAR_cal={ekf_res['far_cal']:.2f} FAR_ho={ekf_res['far_ho']:.2f} | "
          f"S2 TPR={ekf_res['s2']['tpr']:.3f} del={ekf_res['s2']['delay_median_ms']:.1f}ms iso={ekf_res['s2']['iso_acc']:.3f} | "
          f"S3 TPR={ekf_res['s3']['tpr']:.3f} del={ekf_res['s3']['delay_median_ms']:.1f}ms iso={ekf_res['s3']['iso_acc']:.3f}")

    # 2. Q_gamma ablation for AEKF + CUSUM (at fixed q_omega, r_gyro, r_az, nu=0.08)
    rows = []
    chosen_aekf = None
    for qg in Q_GAMMA_GRID:
        cfg = dict(DEFAULT_AEKF_BASE, q_gamma=[qg] * 4, h=1e18)
        det = AEKFCUSUM(P, cfg)
        res = evaluate_detector(det, "h", buckets, proto)
        row = dict(
            q_gamma=qg, nu=cfg["nu"], h=round(res["threshold"], 4),
            far_cal=round(res["far_cal"], 4), far_ho=round(res["far_ho"], 4),
            sigma_e_nom=round(res["sigma_e_nom"], 5), sigma_e_agg=round(res["sigma_e_agg"], 5),
            gamma_rmse=round(res["gamma_rmse"], 5),
            s2_tpr=round(res["s2"]["tpr"], 4), s2_delay_med_ms=round(res["s2"]["delay_median_ms"], 2),
            s2_delay_p95_ms=round(res["s2"]["delay_p95_ms"], 2), s2_iso_acc=round(res["s2"]["iso_acc"], 4),
            s3_tpr=round(res["s3"]["tpr"], 4), s3_delay_med_ms=round(res["s3"]["delay_median_ms"], 2),
            s3m_tpr=round(res["s3m"]["tpr"], 4), s3m_delay_med_ms=round(res["s3m"]["delay_median_ms"], 2),
        )
        rows.append(row)
        print(f"[AEKF q_g={qg:.1e}] h={row['h']:.4f} FAR_ho={row['far_ho']:.2f} "
              f"sig_nom={row['sigma_e_nom']:.4f} sig_agg={row['sigma_e_agg']:.4f} gRMSE={row['gamma_rmse']:.4f} | "
              f"S2 del={row['s2_delay_med_ms']:.1f}ms (p95 {row['s2_delay_p95_ms']:.1f}ms) | "
              f"S3m del={row['s3m_delay_med_ms']:.1f}ms")
        if np.isclose(qg, 3e-3):
            chosen_aekf = (cfg, res)

    if a.out_csv:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.out_csv)

    if a.write:
        ekf_cfg = dict(DEFAULT_EKF_BASE, tau=round(ekf_res["threshold"], 4))
        with open("configs/ekf_chi2.yaml", "w") as f:
            yaml.safe_dump(ekf_cfg, f, sort_keys=False)
        aekf_cfg = dict(chosen_aekf[0], h=round(chosen_aekf[1]["threshold"], 4))
        with open("configs/aekf_cusum.yaml", "w") as f:
            yaml.safe_dump(aekf_cfg, f, sort_keys=False)
        print("wrote configs/ekf_chi2.yaml and configs/aekf_cusum.yaml")


if __name__ == "__main__":
    main()
