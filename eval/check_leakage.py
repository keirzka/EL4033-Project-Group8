"""Fail loudly if evaluation seeds could leak into tuning/training. Run before the final benchmark: make check"""
import argparse
import glob
import sys
import yaml
from .logs import load_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", default="configs")
    ap.add_argument("--logs", default="results/logs")
    a = ap.parse_args()
    proto = yaml.safe_load(open(f"{a.conf}/protocol.yaml"))
    s = proto["seeds"]
    ranges = [("train", *s["train"]), ("val", *s["val"]), ("calib", *s["calib"])]
    bad = []
    for i, (n1, a1, b1) in enumerate(ranges):
        for n2, a2, b2 in ranges[i + 1:]:
            if not (b1 < a2 or b2 < a1):
                bad.append(f"ranges overlap: {n1} and {n2}")
        if b1 >= s["eval_base"]:
            bad.append(f"{n1} range reaches evaluation seeds")
    seen = {}
    for f in glob.glob(f"{a.logs}/*/*/*.npz"):
        m = load_episode(f)["meta"]
        if m["seed"] < s["eval_base"] and not m["scenario"].startswith("CAL"):
            bad.append(f"{f}: seed {m['seed']} below eval_base")
        key = (m["scenario"], m["profile"], m["seed"])
        if key in seen:
            bad.append(f"duplicate seed {key}: {f} and {seen[key]}")
        seen[key] = f
    if bad:
        print("\n".join(bad)); sys.exit(1)
    print(f"ok: seed ranges disjoint; {len(seen)} logs checked")


if __name__ == "__main__":
    main()
