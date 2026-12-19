"""Run the S1-S5 matrix x profiles x seeds. One plant rollout per episode feeds all detectors."""
import argparse
import os
from multiprocessing import Pool
import numpy as np
import yaml
from detectors import registry
from pipeline.run_episode import run_episode
from .logs import save_episode


def load_scenarios(path, names=None):
    """Load a scenarios file. Seed blocks are fixed from the ORIGINAL order so filtering never changes seeds."""
    scn = yaml.safe_load(open(path))
    for i, (_, v) in enumerate(scn["scenarios"].items()):
        v.setdefault("seed_block", i)
    if names:
        scn["scenarios"] = {k: v for k, v in scn["scenarios"].items() if k in names}
    return scn


def build_specs(scn_cfg, proto, profile, seeds_per_cell=None):
    base = proto["seeds"]["eval_base"]
    specs = []
    for si, (sname, s) in enumerate(scn_cfg["scenarios"].items()):
        counter = 0
        block = s.get("seed_block", si)          # supplementary scenarios use their own seed blocks
        common = dict(scenario=sname, profile=profile, wind=s["wind"], noise_scale=s["noise_scale"],
                      maneuver=s.get("maneuver", "dynamic"))
        if "healthy_episodes" in s:
            n = s["healthy_episodes"] if seeds_per_cell is None else max(2, s["healthy_episodes"] // 8)
            for i in range(n):
                specs.append(dict(common, seed=base + 1000 * block + counter, rep=i % 2, fault_motor=0,
                                  severity=1.0, fault_type="none"))
                counter += 1
            continue
        spp = seeds_per_cell or s["seeds_per_cell"]
        for motor in (1, 2, 3, 4):
            for ft in s["fault_types"]:
                for rep in range(spp):
                    specs.append(dict(common, seed=base + 1000 * block + counter, rep=rep, fault_motor=motor,
                                      severity=ft["gamma"], fault_type=ft["type"], ramp_s=ft.get("ramp_s", 0.0)))
                    counter += 1
    return specs


def _run(args):
    spec, det_names, out_dir, conf_root = args
    dets = registry.build_available(det_names, root=conf_root)
    ep = run_episode(spec, dets)
    d = os.path.join(out_dir, spec["scenario"], spec["profile"])
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"m{spec['fault_motor']}_{spec['fault_type']}_{spec['severity']}_s{spec['seed']}.npz")
    save_episode(path, ep)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default=None, help="comma list; default = all in the file")
    ap.add_argument("--scenarios-file", default="scenarios.yaml", help="file inside --conf (e.g. supplement.yaml)")
    ap.add_argument("--profiles", default=None)
    ap.add_argument("--detectors", default=",".join(registry.ALL))
    ap.add_argument("--quick", action="store_true", help="1 seed per cell")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/logs")
    ap.add_argument("--conf", default="configs")
    a = ap.parse_args()
    proto = yaml.safe_load(open(f"{a.conf}/protocol.yaml"))
    scn = load_scenarios(f"{a.conf}/{a.scenarios_file}", a.scenarios.split(",") if a.scenarios else None)
    if "profiles" not in scn:
        scn["profiles"] = yaml.safe_load(open(f"{a.conf}/scenarios.yaml"))["profiles"]
    profiles = a.profiles.split(",") if a.profiles else scn["profiles"]
    det_names = a.detectors.split(",")
    jobs = []
    for prof in profiles:
        for spec in build_specs(scn, proto, prof, 1 if a.quick else None):
            jobs.append((spec, det_names, a.out, a.conf))
    print(f"{len(jobs)} rollouts")
    with Pool(a.workers) as p:
        for i, path in enumerate(p.imap_unordered(_run, jobs), 1):
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}")


if __name__ == "__main__":
    main()
