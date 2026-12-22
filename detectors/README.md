# Classical Estimation Detectors (R3)

Implements the two classical model-based detectors following the frozen contract in `detectors/base.py` and `docs/protocol.md`:

- **`detectors/ekf_chi2.py` (`EKFChi2`)**: 3-state nominal body-frame EKF (`[p, q, r]`, assuming $\gamma = \mathbf{1}_4$, no motor lag, no wind) with 4D measurement `[p, q, r, a_z]`, Joseph-form covariance update, NIS ($\chi^2$) detection statistic (`score = d_k`), and one-sided whitened matched-filter (GLR) projection for motor isolation.
- **`detectors/aekf_cusum.py` (`AEKFCUSUM`)**: 7-state body-frame Augmented EKF (`[p, q, r, g1, g2, g3, g4]`) with random-walk effectiveness $\dot{\gamma} = w_\gamma$, linear time-varying measurement Jacobian $H_k(u_k)$, Joseph-form covariance update, and per-motor one-sided CUSUM on $e_i(k) = 1 - \hat{\gamma}_i(k)$ (`score = max_i g_i(k)`, `info['gamma_hat']` filled).

## Reproducing Validation Tuning and $Q_\gamma$ Ablation

All tuning and ablation strictly use validation seeds inside `seeds.val` (`1000-1999`) from `configs/protocol.yaml`; evaluation seeds (`10000+`) and OOD severities ($\gamma = 0.80$, ramp) are never accessed.

```bash
python -m detectors.tune_classical --write --out-csv detectors/results_r3_ablation.csv
```

## Handoff Values

### For R2 (`eval/theory.py` CUSUM theory curve)
From validation calibration on seeds `1300-1731` with `configs/aekf_cusum.yaml`:
- `nu = 0.08`
- `h = 0.3844`
- Healthy std of $e_i = 1 - \hat{\gamma}_i$:
  - `sigma_e_nominal = 0.0092` (pre-fault nominal flights, no wind, $1\times$ IMU noise)
  - `sigma_e_aggressive_wind = 0.0272` (healthy aggressive flights, OU wind + $2.5\times$ IMU noise)
  - In $\sigma_e$ units (aggressive): $k = \nu / \sigma_{e,\text{agg}} \approx 2.94$, $h / \sigma_{e,\text{agg}} \approx 14.13$.

### For R5 (Analysis — Observability)
Drafted in `report/main.tex` (`\subsection{Observability of $\gam$}`) and programmatically verified via `AEKFCUSUM.observability_matrix(w, u, dt)` in `tests/test_classical_detectors.py`:
- $\mathrm{rank}(\mathcal{O}_c) = 3 + \mathrm{rank}(\mathbf{G}(\mathbf{u}))$, where $\mathbf{G}(\mathbf{u}) = \Lambda \mathbf{M}\,\mathrm{diag}(\mathbf{u})$ and $\det \mathbf{G}(\mathbf{u}) = -\frac{8 l^2 c_\tau}{m J_x J_y J_z}\prod_{i=1}^4 u_i$.
- Full rank 7 iff $u_i > 0\;\forall i$; two-step discrete observability in 20 ms at 100 Hz.
- Hover singular values: roll/pitch $76.13\text{ rad/s}^2$, collective $a_z$ $4.905\text{ m/s}^2$, yaw $4.204\text{ rad/s}^2$ (bottleneck).
