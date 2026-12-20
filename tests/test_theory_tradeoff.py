import numpy as np
from eval import theory
from eval.tradeoff import sweep
from tests.test_alarm_metrics import make_ep


def test_gaussian_tail():
    assert abs(theory.Q(0) - 0.5) < 1e-12
    assert theory.p_detect(1.0, 3.0) > theory.p_fa(1.0)


def test_confirm_probability_monotone():
    assert theory.p_confirm(0.9, 3, 5) > 0.99 and theory.p_confirm(0.05, 3, 5) < 0.002


def test_cusum_arl_matches_tables():
    # one-sided CUSUM, k=0.5, h=5: ARL0 ~ 938 (two-sided ~ 465), ARL1 for a 1-sigma shift ~ 10.4
    assert 900 < theory.arl_cusum(0.5, 5.0, 0.0) < 980
    assert 9.5 < theory.arl_cusum(0.5, 5.0, 1.0) < 11.0


def test_unit_conversions():
    assert abs(theory.far_per_min_from_arl0(6000) - 1.0) < 1e-12
    assert abs(theory.delay_ms_from_arl1(10) - 100.0) < 1e-12


def test_min_detectable_delta_example():
    # report example: d_bar=0.5, sigma=0.1, z_a+z_b ~ 4.3, g = g/4
    v = theory.min_detectable_delta(0.5, 0.1, 9.81 / 4, 1.35e-3, 0.0968)
    assert 0.3 < v < 0.45


def test_sweep_threshold_tradeoff():
    ep = make_ep(np.zeros(300, int), tf=1.4, motor=1)
    score = np.zeros(300); score[150:] = 5.0
    ep["det"]["d"]["score"] = score
    r = sweep([ep], "d", [1.0, 10.0], 3, 5)
    assert r["tpr"][0] == 1.0 and r["tpr"][1] == 0.0
    assert r["far_per_min"][0] == 0.0
