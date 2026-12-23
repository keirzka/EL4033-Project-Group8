# EL4033 Motor Fault Detection for a Quadrotor

Detect and isolate a single motor loss-of-effectiveness fault of a quadrotor from IMU + motor commands, comparing
five detectors: static residual threshold, nominal EKF + chi-square, 7-state body-frame AEKF + CUSUM, 1D-CNN, LSTM.

> Status: Final. Report: [Done](https://drive.google.com/file/d/1WUzUpm8etZj_AMnpJWledZQxUshRSGfV/view?usp=drive_link). Video: TBD. Large files (trained models, raw logs): [Done](https://drive.google.com/file/d/1VJ5B2aFxpOdFsxIX5nNWvpqYfpC8b6D_/view?usp=drive_link) .

## Layout
| Path | Owner | Content |
| --- | --- | --- |
| `sim/` | R1 | quadrotor plant, controller; 12-state quadrotor plant and cascaded PID controller; `mock_*` only used for tests|
| `detectors/` | R2, R3 | `residual_thresh.py` (R2, done); `ekf_chi2.py`, `aekf_cusum.py` (R3, done); `registry.py`, `dummy.py` |
| `learning/` | R4 | data generator, 1D-CNN/LSTM, training, `streaming.py` (done) |
| `pipeline/` | R5 | episode runner (integrated with the actual 12-state plant) |
|`results/` | R2, R5 | benchmark summary tables (`tables/`) and generated figures (`figures/`) |
| `eval/` | R2 | alarm logic, metrics, calibration, benchmark runner, aggregation, plots |
| `configs/` | all | `protocol.yaml`, `scenarios.yaml`, per-detector configs |
| `docs/protocol.md` | all | interface, seeds, metric definitions, open items |
| `docs/TODO_team.md` | all | per-member to-do linked to the shared code |
| `tests/` | all | `pytest` |
| `report/` | all | IEEEtran LaTeX template (`main.tex`, `references.bib`); build with `make -C report` |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
```

## Reproduce (current skeleton, mock plant)
```bash
make calibrate   # writes configs/residual_thresh.yaml from healthy calibration seeds
make quick       # 1 seed per cell over S1-S5, then aggregates to results/tables/
make bench       # full matrix (112 episodes per profile, 2 profiles)
make supplement  # optional extra cells (configs/supplement.yaml)
make check       # seed-leakage check, run before the final benchmark
make timing      # single-thread CPU inference time (replay of logged inputs)
make results     # check + tables (results/tables), figures (results/figures), report/tables/main_results.tex
```
Detectors that are still stubs are skipped automatically.

## Contributors
TBD (name, NIM, Git account), citations, license.
| Role | Name | NIM | GitHub | Main Contributions |
| R5 — Integration & Robustness (PM) | `Muhammad Rafi A.D.` | `13222016` | `@mrafiaddrjt` | `pipeline/`, locked `configs/scenarios.yaml` (S4/S5), balanced 180-episode calibration update (`eval/calibrate_threshold.py`, `configs/residual_thresh.yaml`), final 1,120-episode benchmark run |
