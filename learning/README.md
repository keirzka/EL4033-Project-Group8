# Learning detectors (R4)

```bash
pip install -r requirements.txt
make train        # 3 seeds x {cnn1d, lstm} + 4 CNN ablations, then calibrate tau and write configs
```
Data is generated on the fly from train seeds 0-999 and validation seeds 1000-1999 (`learning/data.py`).
Evaluation seeds (10000+) are never used.

Weights and `results_*.csv` were produced with R1's QuadrotorPlant and cascaded PID (22 Dec 2026).
`results_*.csv` are **validation** numbers (seeds 1100-1174, step faults with gamma <= 0.7, no ramp, episodes cut at
60 deg tilt). Final report numbers must come from the benchmark on evaluation seeds (`make bench && make results`).
Retrain (`make train`) if the plant, controller, references or parameters change. An interrupted training resumes
from `<weights>.ckpt`; delete stale `.ckpt` files after changing code.

Multiple training seeds: `configs/<model>.yaml` points to seed 0; all seeds are compared by
`learning/evaluate.py` (validation seeds). Adding them to the main benchmark needs a change in
`detectors/registry.py` (to be agreed with R2).

`timing_sandbox.csv`: single-thread replay time on a cloud sandbox; re-measure on the report machine.
