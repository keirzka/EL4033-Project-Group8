"""Episode log I/O (.npz, one file per episode and profile). Schema documented in docs/protocol.md."""
import json
import numpy as np

REQUIRED = ["t", "x", "u", "imu", "gamma_true", "meta_json", "t_crash", "t_tilt60"]
META_KEYS = ["scenario", "profile", "seed", "rep", "t_f", "fault_motor", "severity", "fault_type", "wind", "noise_scale"]


def save_episode(path, ep):
    flat = {k: np.asarray(ep[k]) for k in ["t", "x", "u", "imu", "gamma_true"]}
    flat["t_crash"] = np.float64(ep["t_crash"])
    flat["t_tilt60"] = np.float64(ep["t_tilt60"])
    flat["meta_json"] = np.array(json.dumps(ep["meta"]))
    for name, d in ep["det"].items():
        for k, v in d.items():
            flat[f"det/{name}/{k}"] = np.asarray(v)
    np.savez_compressed(path, **flat)


def load_episode(path):
    z = np.load(path, allow_pickle=False)
    ep = {k: z[k] for k in z.files if not k.startswith("det/") and k != "meta_json"}
    ep["meta"] = json.loads(str(z["meta_json"]))
    ep["t_crash"], ep["t_tilt60"] = float(ep["t_crash"]), float(ep["t_tilt60"])
    ep["det"] = {}
    for k in z.files:
        if k.startswith("det/"):
            _, name, field = k.split("/")
            ep["det"].setdefault(name, {})[field] = z[k]
    validate(ep)
    return ep


def validate(ep):
    T = len(ep["t"])
    for k in ["x", "u", "imu", "gamma_true"]:
        assert len(ep[k]) == T, f"{k} length {len(ep[k])} != {T}"
    assert ep["x"].shape[1] == 12 and ep["u"].shape[1] == 4 and ep["imu"].shape[1] == 6
    for k in META_KEYS:
        assert k in ep["meta"], f"meta missing {k}"
    for name, d in ep["det"].items():
        assert len(d["pred_class"]) == T and len(d["score"]) == T, f"detector {name} length mismatch"
