"""Build detectors by name. Detectors that are still stubs are skipped with a warning."""
import os
import yaml
from sim.params import QuadParams

ALL = ["residual_thresh", "ekf_chi2", "aekf_cusum", "cnn1d", "lstm"]


def _cfg(name, root="configs"):
    path = os.path.join(root, f"{name}.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def build(name, params=None, root="configs"):
    params = params or QuadParams()
    if name == "residual_thresh":
        from .residual_thresh import ResidualThreshold
        return ResidualThreshold.from_config(params, _cfg(name, root))
    if name == "dummy":
        from .dummy import DummyDetector
        return DummyDetector()
    if name == "ekf_chi2":
        from .ekf_chi2 import EKFChi2
        return EKFChi2(params, _cfg(name, root))
    if name == "aekf_cusum":
        from .aekf_cusum import AEKFCUSUM
        return AEKFCUSUM(params, _cfg(name, root))
    if name in ("cnn1d", "lstm"):
        from learning.streaming import CNN1DDetector, LSTMDetector
        return (CNN1DDetector if name == "cnn1d" else LSTMDetector)(_cfg(name, root))
    raise KeyError(name)


def build_available(names, params=None, root="configs"):
    dets = []
    for n in names:
        try:
            dets.append(build(n, params, root))
        except (NotImplementedError, FileNotFoundError) as e:
            print(f"[registry] skip {n}: {e}")
    return dets
