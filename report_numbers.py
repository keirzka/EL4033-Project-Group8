"""Numbers quoted in the R2 report sections (Analysis: trade-off and minimum detectable fault).
Run from the repo root:  python report_numbers.py     (needs configs/residual_thresh.yaml, the real plant)
Closed-loop check uses VALIDATION seeds (1000+), never evaluation seeds (>= 10000)."""
import numpy as np, yaml
from scipy.stats import norm
from scipy.optimize import brentq
from sim.params import QuadParams
from detectors.residual_thresh import ResidualThreshold
from pipeline.run_episode import run_episode
from eval.alarm_logic import confirm_sequence
from eval.theory import Q, p_confirm, arl_cusum, far_per_min_from_arl0, delay_ms_from_arl1

P = QuadParams(); cfg = yaml.safe_load(open("configs/residual_thresh.yaml"))
proto = yaml.safe_load(open("configs/protocol.yaml")); Mn, Nn = proto["alarm"]["M"], proto["alarm"]["N"]
sig, tau = np.array(cfg["sigma"]), cfg["tau"]
print("tau", round(tau, 2), "sigma", np.round(sig, 4))

# (1) Gaussian-ideal threshold for the common FAR target (4 channels, two-sided, onset rate <= steps rate)
def far_gauss(t):
    p = 1 - (1 - 2 * Q(t)) ** 4
    return 6000 * p_confirm(p, Mn, Nn)
t_id = brentq(lambda t: far_gauss(t) - proto["far_target_per_min"], 1.5, 8)
print("Gaussian-ideal tau for 1 FA/min:", round(t_id, 2))

# (2) hover signature in sigma units per unit loss of effectiveness, and delta_min
Lam = np.diag([1 / P.m, 1 / P.J[0], 1 / P.J[1], 1 / P.J[2]])
g = np.abs(Lam @ P.M()[:, 0]) * P.hover_thrust / sig
j = int(np.argmax(g))
print("signature [az,pdot,qdot,rdot] (sigma/unit):", np.round(g, 2), "best channel", j)
for name, t in (("calibrated", tau), ("Gaussian-ideal", t_id)):
    print(f"delta_min {name}: P_D=0.5 -> {t / g[j]:.3f}, P_D=0.99 -> {(t + norm.isf(0.01)) / g[j]:.3f}")

# (3) CUSUM theory from R3's handoff (configs/aekf_cusum.yaml)
nu, h = 0.08, 0.3844
for name, s in (("aggressive", 0.02723), ("nominal", 0.00916)):
    k, hn = nu / s, h / s
    a0 = arl_cusum(k, hn, 0.0) if 2 * k * (hn + 1.166) < 700 else float("inf")
    print(f"CUSUM {name}: k={k:.2f} h={hn:.1f} ARL0={a0:.3g} steps")
    for gm in (0.8, 0.7, 0.5, 0.25, 0.0):
        mu = (1 - gm) / s
        print(f"   gamma={gm}: mu={mu:.1f}  ARL1={arl_cusum(k, hn, mu):.2f} steps = {delay_ms_from_arl1(arl_cusum(k, hn, mu)):.1f} ms")

# (4) closed-loop check on validation seeds: no wind, nominal noise, hover and figure-eight
print("closed-loop residual baseline (val seeds 1000-1007, no wind):")
for gm in (0.90, 0.85, 0.80):
    det_, ui = [], []
    for prof in ("hover", "figure8"):
        for s in range(1000, 1008):
            spec = dict(scenario="V", profile=prof, maneuver="dynamic", seed=s, rep=0, fault_motor=1 + s % 4,
                        severity=gm, fault_type="step", wind=False, noise_scale=1.0)
            ep = run_episode(spec, [ResidualThreshold.from_config(P, cfg)])
            t, tf = ep["t"], ep["meta"]["t_f"]
            sc = ep["det"]["residual_thresh"]["score"]
            c = confirm_sequence((sc > tau).astype(int), Mn, Nn)
            win = (t >= tf) & (t < tf + 1.5)
            det_.append(bool(np.any(c[win] != 0)))
            ui.append(ep["u"][(t >= tf) & (t < tf + 0.3), spec["fault_motor"] - 1].max() / P.hover_thrust)
    print(f"   gamma={gm}: detected {np.mean(det_):.2f} of {len(det_)}, faulty-motor command up to {np.mean(ui):.2f} x hover thrust")
