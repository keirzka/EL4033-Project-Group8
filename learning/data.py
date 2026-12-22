"""Dataset generator (R4). Uses train seeds (0-999) and validation seeds (1000-1999) only.
Labels are per time step: 0 while all gamma == 1, else the faulty motor. Episodes are truncated at the
first 60 deg tilt so that post-crash dynamics cannot bias the classifier.
NOTE: runs on whatever plant pipeline.run_episode uses (R1's QuadrotorPlant)."""
import numpy as np
import yaml
from pipeline.run_episode import run_episode

SEVERITIES = (0.0, 0.25, 0.5, 0.7)
# name: (first seed, episodes, split in protocol.yaml)
SPLITS = {"train": (0, 350, "train"), "val": (1000, 75, "val"),
          "test": (1100, 75, "val"), "far": (1200, 40, "val")}


def make_spec(seed, i, split):
    rng = np.random.default_rng([seed, 4])
    healthy = split == "far" or i % 5 == 0                 # 20 % healthy
    wind = bool(i % 2) if split == "far" else bool(rng.random() < 0.3)
    noise = (2.5 if wind else 1.0) if split == "far" else float(rng.uniform(1.0, 1.5))
    aggressive = wind if split == "far" else bool(rng.random() < 0.2)
    return dict(scenario=f"R4_{split}", profile=("hover", "figure8")[int(rng.integers(2))], seed=seed, rep=0,
                fault_motor=0 if healthy else int(rng.integers(1, 5)),
                severity=1.0 if healthy else float(rng.choice(SEVERITIES)),
                fault_type="none" if healthy else "step", wind=wind, noise_scale=noise,
                maneuver="aggressive" if aggressive else "dynamic")


def generate(split, protocol="configs/protocol.yaml"):
    first, n, key = SPLITS[split]
    lo, hi = yaml.safe_load(open(protocol))["seeds"][key]
    assert lo <= first and first + n - 1 <= hi, "seed range violates protocol"
    eps = []
    for i in range(n):
        ep = run_episode(make_spec(first + i, i, split), [])
        bad = np.max(np.abs(ep["x"][:, 6:8]), axis=1) > np.deg2rad(60)
        end = int(np.argmax(bad)) if bad.any() else len(bad)
        for k in ("t", "x", "u", "imu", "gamma_true"):
            ep[k] = ep[k][:end]
        ep["features"] = np.hstack([ep["imu"], ep["u"]]).astype(np.float32)
        faulty = np.any(ep["gamma_true"] < 0.999, axis=1)
        ep["label"] = np.where(faulty, ep["meta"]["fault_motor"], 0)
        eps.append(ep)
    return eps
