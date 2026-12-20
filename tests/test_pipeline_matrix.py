import yaml
from eval.run_benchmark import build_specs, load_scenarios
from detectors.dummy import DummyDetector
from detectors.residual_thresh import ResidualThreshold
from pipeline.run_episode import run_episode
from sim.params import QuadParams
from eval.logs import save_episode, load_episode

proto = yaml.safe_load(open("configs/protocol.yaml"))
scn = yaml.safe_load(open("configs/scenarios.yaml"))


def test_matrix_counts_match_plan():
    specs = build_specs(scn, proto, "hover")
    counts = {}
    for s in specs:
        counts[s["scenario"]] = counts.get(s["scenario"], 0) + 1
    assert counts == {"S1": 16, "S2": 32, "S3": 16, "S4": 16, "S5": 32}
    assert sum(counts.values()) == 112
    assert len({s["seed"] for s in specs}) == 112          # unique seeds


def test_eval_seeds_disjoint_from_other_splits():
    specs = build_specs(scn, proto, "hover")
    assert min(s["seed"] for s in specs) >= proto["seeds"]["eval_base"] > proto["seeds"]["calib"][1]


def test_episode_roundtrip(tmp_path):
    P = QuadParams()
    spec = dict(scenario="T", profile="hover", seed=1, rep=0, fault_motor=1, severity=0.0, fault_type="step",
                wind=False, noise_scale=1.0)
    dets = [DummyDetector(), ResidualThreshold(P.m, P.J, P.M(), [0.05, 0.5, 0.5, 0.5], 6.0)]
    ep = run_episode(spec, dets)
    assert 2.0 <= ep["meta"]["t_f"] <= 5.5 and len(ep["t"]) > 100
    save_episode(tmp_path / "e.npz", ep)
    back = load_episode(tmp_path / "e.npz")
    assert set(back["det"]) == {"dummy", "residual_thresh"}


def test_supplement_seeds_do_not_collide_with_main():
    sup = yaml.safe_load(open("configs/supplement.yaml"))
    sup["profiles"] = ["hover"]
    main_seeds = {s["seed"] for s in build_specs(scn, proto, "hover")}
    sup_seeds = {s["seed"] for s in build_specs(sup, proto, "hover")}
    assert not (main_seeds & sup_seeds) and len(sup_seeds) == 16 + 100


def test_filtering_scenarios_keeps_seeds():
    def ids(c):
        return {(s["scenario"], s["fault_motor"], s["severity"], s["rep"]): s["seed"] for s in build_specs(c, proto, "hover")}
    full = ids(load_scenarios("configs/scenarios.yaml"))
    sub = ids(load_scenarios("configs/scenarios.yaml", ["S3"]))
    assert sub and all(full[k] == v for k, v in sub.items())
