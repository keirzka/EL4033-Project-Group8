PY ?= python

.PHONY: install test quick calibrate bench results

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

results:
	$(PY) -m eval.aggregate
	$(PY) -m eval.plots
