# Team TODO linked to R2's code (eval/, residual_thresh, protocol)

Snapshot: 19 Des 2026. Branch with R2's work: `r2/baseline-eval` (PR reviewer: R1). Protocol: `docs/protocol.md`.
Nothing below can be skipped without breaking the shared benchmark; items marked BLOCKER stop R2's final results.

## R1: Quadrotor and fault simulation
- [ ] BLOCKER: wire the real plant and controller into `pipeline/run_episode.py` (same signatures as `sim/mock_plant.py`, `sim/mock_controller.py`)
- [ ] BLOCKER: replace PLACEHOLDER values in `sim/params.py` (m, J, l, c_tau, tau_m, drag k_d, IMU noise std, bias drift)
- [ ] Answer protocol section 2: is `imu_meas` a sample or an average at 100 Hz; is `u_k` the command applied during the interval that produced `imu_k`
- [ ] Provide the `hover` and `figure8` references (and an `aggressive` variant for S4) via the `ref` argument of `controller.act`
- [ ] Confirm fault semantics: step at t_f, ramp from 1.0 to gamma over `ramp_s`; `gamma_true` logged every step
- [ ] Review the PR `r2/baseline-eval`

## R3: Classical estimation
- [x] `detectors/ekf_chi2.py` and `detectors/aekf_cusum.py` following `detectors/base.py` (score semantics: protocol section 8)
- [x] Add `configs/ekf_chi2.yaml`, `configs/aekf_cusum.yaml`; `info['gamma_hat']` filled for the AEKF
- [x] Tune Q, R, nu, h on validation seeds 1000-1999 only, to the common FAR target (`far_target_per_min`); `eval.calibrate_threshold.calibrate_tau` works on any logged score (`detectors/tune_classical.py`, `detectors/results_r3_ablation.csv`)
- [x] Send R2: sigma_e (healthy std of e_i = 1 - gamma_hat_i), nu and h, to draw the CUSUM theory curve (`eval/theory.py`) — `nu = 0.08`, `h = 0.3844`, `sigma_e_nominal = 0.00916`, `sigma_e_agg = 0.02723` (also noted in `eval/theory.py`, `configs/aekf_cusum.yaml`, and `detectors/README.md`)
- [x] Send R5: observability argument for Analysis (drafted in `report/main.tex` Section IV-A and verified in `tests/test_classical_detectors.py`)

## R4: Learning
- [ ] `learning/streaming.py`: `CNN1DDetector`, `LSTMDetector` (W=30, standardization from training stats, raw per-step class, score = 1 - P(healthy))
- [ ] Add `configs/cnn1d.yaml`, `configs/lstm.yaml` (weights path or link, normalization stats)
- [ ] Dataset only from seeds 0-999, validation 1000-1999; never touch 10000+ (run `make check`)
- [ ] DECISION NEEDED: how to expose 3-5 training seeds to the benchmark (proposal: names `cnn1d_s0..s4`, aggregate reports mean +/- std over them); tell R2 so aggregation can be extended
- [ ] Report single-thread CPU time with `make timing`; real-time budget 10 ms
- [ ] Review: R2 reviews R4's PR

## R5: Integration and robustness (PM)
- [ ] DECISIONS in `configs/scenarios.yaml` OPEN fields: S5 wind? ramp end value and duration? S4 noise level?
- [ ] DECISION: run supplementary cells S3b (gamma 0.70/0.80 with wind) and S4x (100 extra healthy episodes) from `configs/supplement.yaml`?
- [ ] Take over or keep `pipeline/run_episode.py` (must keep `run_episode(spec, detectors) -> log dict`); profiles `hover`, `figure8`
- [ ] Freeze: tag `freeze-v1` after R3 and R4 merge; then run `make check && make bench && make results`
- [ ] Use `results/tables/*.csv` and `results/figures/*.pdf` for Abstract, Analysis, Discussion, Conclusion
- [ ] Upload the PDF to Edunex on 22 Des and confirm who does it

## Everyone
- [ ] Object to `docs/protocol.md` now or accept it as the default
- [ ] Send R2 your name, NIM, sections, code and experiments for the Contribution Table, and your GenAI usage (tool, purpose, parts), by 20 Des
