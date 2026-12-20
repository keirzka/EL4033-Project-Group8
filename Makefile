PY ?= python
DETS ?= residual_thresh,ekf_chi2,aekf_cusum,cnn1d,lstm

.PHONY: install test quick calibrate bench supplement check timing results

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
