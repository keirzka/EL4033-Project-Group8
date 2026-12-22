"""run_episode (owner: R5; R2 provides this working version on MockPlant so the harness runs end to end).

One plant rollout feeds ALL detectors (the controller never uses detector output), so each detector sees
the exact same data. Convention: imu_k is measured at the end of the step in which u_k was applied;
detector.update(imu_k, u_k, dt) is called after plant.step.
"""
import time
import numpy as np
from sim.params import QuadParams
from sim.plant import QuadrotorPlant
from sim.controller import CascadedPIDController
from sim.trajectories import get_reference


def make_gamma(spec, t, t_f):
    g = np.ones(4)
    m = spec["fault_motor"]
    if m == 0 or spec["fault_type"] == "none" or t < t_f:
        return g
    if spec["fault_type"] == "step":
        g[m - 1] = spec["severity"]
    else:  # ramp from 1.0 to severity over ramp_s
        a = min(1.0, (t - t_f) / spec["ramp_s"])
        g[m - 1] = 1.0 - a * (1.0 - spec["severity"])
    return g


def run_episode(spec, detectors, params=None, plant_cls=QuadrotorPlant, controller_cls=CascadedPIDController,
                dt=0.01, max_t=8.0, post_fault_s=1.5, t_fault_range=(2.0, 5.5)):
    params = params or QuadParams()
    ss = np.random.SeedSequence(spec["seed"])
    rng_fault, rng_wind, plant_seed = [np.random.default_rng(s) for s in ss.spawn(3)]
    plant = plant_cls(params, seed=int(plant_seed.integers(2**31)), noise_scale=spec["noise_scale"])
    ctrl = controller_cls(params)
    plant.reset(); ctrl.reset()
    for d in detectors:
        d.reset()
    faulty = spec["fault_motor"] > 0
    t_f = float(rng_fault.uniform(*t_fault_range)) if faulty else float("nan")
    t_end = min(max_t, t_f + post_fault_s) if faulty else max_t
    x = plant.initial_state()
    ref_name = "aggressive" if spec.get("maneuver") == "aggressive" else spec["profile"]
    wind = np.zeros(3)
    ou_sigma = 1.0 if spec["wind"] else 0.0
    n = int(round(t_end / dt))
    T, X, U, IMU, G = [], [], [], [], []
    out = {d.name: dict(pred_class=[], score=[], infer_ms=[], gamma_hat=[], raw_stat=[]) for d in detectors}
    t_crash = t_tilt60 = float("nan")
    for k in range(n):
        t = k * dt
        u = ctrl.act(x, get_reference(ref_name, t))
        gamma = make_gamma(spec, t, t_f)
        wind += -wind / 1.0 * dt + ou_sigma * np.sqrt(dt) * rng_wind.normal(size=3)
        x, imu, crashed = plant.step(x, u, gamma, wind, dt)
        T.append(t + dt); X.append(x); U.append(u); IMU.append(imu); G.append(gamma)
        if np.isnan(t_tilt60) and max(abs(x[6]), abs(x[7])) > np.deg2rad(60):
            t_tilt60 = t + dt
        for d in detectors:
            t0 = time.perf_counter()
            cls, score, info = d.update(imu, u, dt)
            ms = 1e3 * (time.perf_counter() - t0)
            o = out[d.name]
            o["pred_class"].append(cls); o["score"].append(score); o["infer_ms"].append(ms)
            gh = info.get("gamma_hat")
            o["gamma_hat"].append(np.full(4, np.nan) if gh is None else np.asarray(gh, dtype=float))
            rs = info.get("raw_stat")
            o["raw_stat"].append(np.full(4, np.nan) if rs is None else np.asarray(rs, dtype=float))
        if crashed:
            t_crash = t + dt
            break
    det = {name: {k: np.asarray(v) for k, v in o.items()} for name, o in out.items()}
    meta = dict(scenario=spec["scenario"], profile=spec["profile"], seed=spec["seed"], rep=spec.get("rep", 0),
                t_f=t_f, fault_motor=spec["fault_motor"], severity=spec["severity"],
                fault_type=spec["fault_type"], wind=spec["wind"], noise_scale=spec["noise_scale"])
    return dict(t=np.asarray(T), x=np.asarray(X), u=np.asarray(U), imu=np.asarray(IMU),
                gamma_true=np.asarray(G), t_crash=t_crash, t_tilt60=t_tilt60, meta=meta, det=det)
