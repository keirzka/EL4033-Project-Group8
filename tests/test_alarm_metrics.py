import numpy as np
from eval.alarm_logic import confirm_sequence
from eval.metrics import episode_metrics, summarize, confusion_matrix


def make_ep(pred, tf, motor, n=300, t_crash=np.nan, t_tilt=np.nan):
    t = (np.arange(n) + 1) * 0.01
    pred = np.pad(np.asarray(pred), (0, max(0, n - len(pred))))[:n]
    meta = dict(scenario="T", profile="hover", seed=0, rep=0, t_f=tf, fault_motor=motor, severity=0.5,
                fault_type="step", wind=False, noise_scale=1.0)
    return dict(t=t, meta=meta, t_crash=t_crash, t_tilt60=t_tilt,
                det={"d": dict(pred_class=pred, score=np.zeros(n), infer_ms=np.zeros(n))})


def test_single_blip_is_not_alarm():
    assert confirm_sequence([0, 1, 0, 0, 0, 0], 3, 5).sum() == 0


def test_delay_120ms_detected():
    pred = np.zeros(300, int)
    pred[150:] = 2                      # raw alarms from 1.51 s
    ep = make_ep(pred, tf=1.4, motor=2)
    m = episode_metrics(ep, "d", 3, 5)
    assert m["detected"] and m["correct"]
    # confirmation needs 3 raw alarms: confirmed at index 152 -> t=1.53 -> delay ~130 ms
    assert abs(m["delay_ms"] - 130) < 1e-6


def test_missed_fault():
    m = episode_metrics(make_ep(np.zeros(300, int), 1.4, 1), "d")
    assert not m["detected"] and m["pred"] == 0


def test_wrong_motor():
    pred = np.zeros(300, int); pred[150:] = 3
    m = episode_metrics(make_ep(pred, 1.4, 1), "d")
    assert m["detected"] and not m["correct"] and m["pred"] == 3


def test_false_alarm_healthy():
    pred = np.zeros(300, int); pred[100:] = 1
    m = episode_metrics(make_ep(pred, np.nan, 0), "d")
    assert m["fa_onsets"] == 1 and abs(m["pre_time_s"] - 3.0) < 1e-9


def test_alarm_after_crash_not_pre_crash():
    pred = np.zeros(300, int); pred[150:] = 1
    m = episode_metrics(make_ep(pred, 1.4, 1, t_crash=1.45), "d")
    assert m["detected"] and not m["pre_crash"]


def test_summary_and_confusion():
    eps = [episode_metrics(make_ep(np.r_[np.zeros(150, int), np.ones(150, int)], 1.4, 1), "d"),
           episode_metrics(make_ep(np.zeros(300, int), 1.4, 2), "d")]
    s = summarize(eps)
    assert s["tpr"] == 0.5 and s["iso_acc"] == 1.0
    cm = confusion_matrix(eps)
    assert cm[1, 1] == 1 and cm[2, 0] == 1
