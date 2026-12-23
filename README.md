# EL4033 Motor Fault Detection for a Quadrotor

Detect and isolate a single motor loss-of-effectiveness fault of a quadrotor from IMU + motor commands, comparing
five detectors: static residual threshold, nominal EKF + chi-square, 7-state body-frame AEKF + CUSUM, 1D-CNN, LSTM.

> Status: Final\
> Report: https://drive.google.com/file/d/1UCKlHRWU0VvCp07v7c3DyDZkhg-oSonY/view?usp=drive_link \
> Video: https://youtu.be/OxOb0v2LXtA \
> Large files (trained models, raw logs): https://drive.google.com/file/d/1ClwWH4G0XgRgNYSGcrS0iVy8ZdAUHNlK/view?usp=sharing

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

| Role | Name | NIM | GitHub | Main Contributions |
| :--- | :--- | :--- | :--- | :--- |
| R1 — Quadrotor & Fault Simulation | Ibrahim Hanif Mulyana | `13222111` | `@ibrhmhnfm` | `sim/`, plant validation (hover, tracking, crash dynamics), Problem Formulation & Modelling |
| R2 — Baseline & Evaluation | Keisha Rizka Syofyani | `13524073` | `@keirzka` | `detectors/residual_thresh.py`, `eval/`, `report_numbers.py`, threshold calibration, cross-detector benchmark, Introduction & Related Work, Experimental Setup |
| R3 — Classical Estimation | Didan Attaric | `13222105` | `@ddaedan` | `detectors/` (`ekf_chi2.py`, `aekf_cusum.py`, `tune_classical.py`), tuning Q/R/ν/h, EKF vs. AEKF, Q_γ ablation, observability analysis |
| R4 — Deep Learning | Kholida Rezki Khoiriah | `13222071` | `@rezkikholida` | `learning/`, window and feature ablations, CNN vs. LSTM (3–5 seeds), Methods (deep learning) |
| R5 — Integration & Robustness (PM) | Muhammad Rafi Ad Darajat | `13222016` | `@mrafiaddrjt` | `pipeline/`, locked `configs/scenarios.yaml` (S4/S5), balanced 180-episode calibration update (`eval/calibrate_threshold.py`, `configs/residual_thresh.yaml`), final 1,120-episode benchmark run, Abstract/Analysis/Discussion/Conclusion |
