# Interface and evaluation protocol (PROPOSAL by R2, 17 Dec 2026)

Status: **proposed default**. In force unless a team member objects (issue/PR/chat) before **Fri 18 Dec 12:00 WIB**
(adjust this deadline when announcing). Anything marked OPEN is not decided by the work plan and needs an owner's answer.
Changes after freeze (18 Dec) need a PR and an announcement to the whole group.

## 1. Frozen contract (from the work plan, 9 Dec)
World ENU, body FLU. Motor 1=FR(CCW), 2=FL(CW), 3=BL(CCW), 4=BR(CW).
`x=[px,py,pz,vx,vy,vz,phi,theta,psi,p,q,r]`, `u=[u1..u4]` (N), `imu=[ax,ay,az,p,q,r]`, `gamma=[g1..g4]`.
`plant.step(x,u,gamma,wind,dt)->(x_next,imu_meas,crashed)`; `controller.act(x_meas,ref)->u`;
`detector.update(imu_meas,u,dt)->(pred_class,score,info)`; `pred_class` 0 healthy, 1..4 motor.
Allocation matrix `M` is defined once in `sim/params.py` (`QuadParams.M()`).

## 2. Timing convention (OPEN for R1 to confirm)
- Plant runs 200 Hz, detectors 100 Hz: the pipeline holds `u` constant over 2 plant substeps, then returns one `imu_meas`.
- `imu_meas_k` is measured at the END of the step in which `u_k` was applied; `detector.update(imu_k, u_k, 0.01)` is called after `plant.step`.
- `imu_meas` is a sample (not an average) at the end of the step. R1: confirm, or tell us the actual rule.
- Parameters (m, J, l, c_tau, tau_m, drag k_d, IMU noise std) live in `sim/params.py`. The current values are PLACEHOLDERS.

## 3. Seed split
| Split | Seeds | Used by |
| --- | --- | --- |
| train | 0-999 | R4 dataset |
| validation / tuning | 1000-1999 | R3 (Q,R,nu,h), R4 (early stopping, M-of-N) |
| calibration | 2000-2199 | R2 baseline threshold |
| evaluation | 10000+ | frozen; nobody tunes on it; used only for the final benchmark |

## 4. Alarm confirmation and metric definitions
- One shared module `eval/alarm_logic.py` for ALL detectors: confirmed alarm if >= M of the last N raw steps have `pred_class != 0` (default M=3, N=5); confirmed class = most frequent non-zero class in the window.
- Delay = (first confirmed alarm at/after `t_f`) - `t_f`. Detected if delay <= 1.5 s. Correct isolation = class at that moment equals the faulty motor. Ramp faults: `t_f` = ramp start.
- Pre-crash = alarm before min(t_crash, t_tilt60). FAR: confirmed-alarm onsets for t < t_f (S1/S2/S3/S5) or the whole episode (S4), reported as % of episodes and per minute.
- Confusion matrix 5x5 at episode level; undetected faults count as prediction 0. See `eval/metrics.py`.
- Statistics: mean +/- std across seed replicates (`rep`), Wilson 95% CI for pooled rates.

## 5. Same operating point for every detector
All detectors are tuned on healthy aggressive data from the validation/calibration seeds to the same target FAR (default <= 1 false alarm per minute, `configs/protocol.yaml`), then compared on delay/TPR at that point. Trade-off curves are produced by sweeping the threshold.

## 6. Logs
One `.npz` per episode and profile, written by `eval/logs.py` (`save_episode`/`load_episode`/`validate`).
Keys: `t[T]`, `x[T,12]`, `u[T,4]`, `imu[T,6]`, `gamma_true[T,4]`, `t_crash`, `t_tilt60`, `meta_json`
(scenario, profile, seed, rep, t_f, fault_motor, severity, fault_type, wind, noise_scale), and per detector
`det/<name>/{pred_class,score,infer_ms,gamma_hat,raw_stat}`.
`infer_ms` is measured by the pipeline around `update()` (perf_counter), not by the detector.

## 7. Runner boundary (R2 / R5)
- R5 owns `pipeline/` (scenario runner, wind/noise/OOD config). `pipeline/run_episode.py` is a working version on `MockPlant` provided by R2; R5 may replace the internals but must keep `run_episode(spec, detectors) -> log dict`.
- R2 owns `eval/` (metrics, calibration, multi-seed benchmark, aggregation, plots).
- The controller never uses detector output (no reconfiguration), so one rollout feeds all detectors.

## OPEN items
1. R5: S5 with or without wind? Ramp end value and duration? S4 noise level? (placeholders in `configs/scenarios.yaml`)
2. R5: add supplementary cell S3b (wind + gamma 0.70/0.80)? The plan has no cell testing gamma = 0.80 with wind.
3. R1: timing convention (section 2) and the real plant parameters.
4. Who writes Results, Contribution Table, GenAI Declaration (proposal: R2).

## 8. Detector `score` semantics (needed by eval/tradeoff.py and calibration)
`score` must be a scalar statistic such that the detector's raw alarm is `score > threshold` (residual norm for the baseline,
chi-square statistic for EKF, max_i g_i for CUSUM, 1 - P(healthy) for CNN/LSTM). `pred_class` is the raw per-step class
(0 when no alarm). The M-of-N confirmation is applied outside the detector by `eval/alarm_logic.py`.
Detectors register in `detectors/registry.py` and read `configs/<name>.yaml`.
