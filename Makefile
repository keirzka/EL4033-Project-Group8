PY ?= python
DETS ?= residual_thresh,ekf_chi2,aekf_cusum,cnn1d,lstm

.PHONY: train install test quick calibrate bench supplement check timing results

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

# 1 seed per cell, fast sanity run of the whole matrix with whatever detectors exist
quick:
	$(PY) -m eval.run_benchmark --quick --workers 2
	$(PY) -m eval.aggregate

calibrate:
	$(PY) -m eval.calibrate_threshold --episodes 40

bench:
	$(PY) -m eval.run_benchmark --workers 4

supplement:
	$(PY) -m eval.run_benchmark --scenarios-file supplement.yaml --workers 4 --out results/logs_supp

check:
	$(PY) -m eval.check_leakage

timing:
	$(PY) -m eval.timing --logs results/logs/S2 --n 10 --detectors $(DETS)

results: check
	$(PY) -m eval.aggregate
	$(PY) -m eval.plots
	$(PY) -m eval.tables_tex

train:
	for m in cnn1d lstm; do for s in 0 1 2; do $(PY) -m learning.train --model $$m --seed $$s; done; done
	for w in 10 50; do $(PY) -m learning.train --model cnn1d --window $$w --out learning/weights/ablation/cnn1d_W$$w.pt; done
	for f in imu cmd; do $(PY) -m learning.train --model cnn1d --features $$f --out learning/weights/ablation/cnn1d_$$f.pt; done
	$(PY) -m learning.evaluate learning/weights/*.pt --write
	$(PY) -m learning.evaluate learning/weights/ablation/*.pt --out learning/results_ablation.csv
