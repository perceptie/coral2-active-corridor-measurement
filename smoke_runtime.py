"""Run small CPU simulations in a disposable copy and report archive agreement."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
SUITES = ("single-bay", "fleet", "compound")


def read_data(name):
    return json.loads((ROOT / "data" / name).read_bytes())


def recorded_chain(ev, trace):
    """Apply archived commands to fresh physics, separately from policy evaluation."""
    scene, sku, _ = ev.load_scene("chain", trace["seed"])
    cfg = ev.config("nominal")
    env = ev.Env(cfg, mode="observe_clear_grasp")
    env.cache = {}
    belief, _ = ev.build("full", cfg, sku, "B")
    with ev.shape_physics():
        with patch.object(ev.ex, "belief_for", lambda *args: belief):
            env.initialize(scene, trace["seed"], "nominal", 0, 0)
        for step in trace["steps"]:
            assert ev.pack(asdict(env._scene)) == ev.pack(step["scene_before"])
            if step["frame"] is not None:
                frame = ev.observe_record(env, belief)
                # The published camera also contains post hoc rendering annotations.
                for key, value in frame.items():
                    if key != "camera":
                        assert ev.pack(value) == ev.pack(step["frame"][key]), key
                assert frame["camera"]["view"] == step["frame"]["camera"]["view"]
            _, _, _, _, info = env.step(step["action"])
            assert ev.pack(info) == ev.pack(step["info"])
            assert ev.pack(asdict(env._scene)) == ev.pack(step["scene_after"])
    assert env.status == "retrieved" and env.clears == 2
    print(f"B-2 recorded commands only: {len(trace['steps'])} actions, {env.status}")


def single_bay():
    sys.path.insert(0, str(CODE / "perception_clearing"))
    import evaluate as ev

    traces = read_data("exact_trajectories.json")["trajectories"]
    cases = (("V", "held", 1900009, "V"), ("B-1", "held", 1900009, "B"),
             ("B-2", "chain", 2600000, None))
    matched = True
    for label, stage, seed, regime in cases:
        scene, sku, reg = ev.load_scene(stage, seed, regime)
        sensor = "nominal" if stage == "chain" else "structured_patch_5x5"
        with ev.shape_physics() if stage == "chain" else nullcontext():
            row, trace = ev.episode(stage, scene, sku, reg, seed, sensor, "full", "B", {}, True)
        ref = traces[label]
        assert trace["initial"] == ref["initial"]
        assert trace["frame0_sha256"] == ref["frame0_sha256"]
        assert trace["steps"] and trace["final_status"] != "active"
        assert row["online_sha256"] == ev.sha(ev.pack(trace))
        if stage == "held":
            assert row["success"] and row["clears"] == (label == "B-1")
        same = row["online_sha256"] == ref["recorded_online_sha256"]
        matched &= same
        print(f"{label} online: seed={seed} status={row['status']} views={row['views']} "
              f"clears={row['clears']} sha256={row['online_sha256']} archive_match={same}")
        if not same:
            for i, (live, old) in enumerate(zip(trace["steps"], ref["steps"])):
                if ev.pack(live["action"]) != ev.pack(old["action"]):
                    print(f"  first different action [{i}]: {live['action']} vs {old['action']}")
                    break
    recorded_chain(ev, traces["B-2"])
    return matched


def fleet():
    sys.path.insert(0, str(CODE / "fleet_async"))
    import sync
    from check_inputs import verify_weights
    from radio_audit import radio_episode

    sc, ep = sync.BSC[0], 8000000
    data = read_data("fleet_async_scaling.json")
    print("Verified checkpoints:", len(verify_weights(data["environment"])))
    sync.init()
    assert ep == data["design"]["heldout"][0]
    metrics = ("retrieved", "arrived", "throughput", "awar", "revisions_per_episode",
               "decisions", "makespan")
    matched = True
    for name in ("PipeMatch", "HybMatch", "CORAL-v1", "HeteroMRTA-RL", "Balanced", "Naive-Async"):
        group, cell = "main", "/".join(sc)
        if name in ("Balanced", "Naive-Async"):
            group, cell = "radio", cell + "@3s/15%"
            row = radio_episode(sc, ep, name, point=(3., .15))
            assert row["physical_starts"] > 0 and row["direct_revision_max_robots"] <= 3
        elif name in ("PipeMatch", "HybMatch"):
            row = sync.pipeline(sc, ep, name, 101 if name == "HybMatch" else 0)
        else:
            row = sync.baseline(sc, ep, name, 101)
        assert row["sc"] == "/".join(sc) and row["ep"] == ep
        assert 0 <= row["retrieved"] <= row["arrived"] == 18
        assert row["decisions"] > 0 and all(math.isfinite(row[k]) for k in metrics)
        assert math.isclose(row["throughput"], 60 * row["retrieved"] / row["makespan"])
        # The first weight is seed 101 for learned policies. Column zero is ep.
        ref = data["raw"][group][cell][name]
        changed = [k for k in metrics if row[k] != ref[k][0][0]]
        matched &= not changed
        print(f"{name}: retrieved={row['retrieved']}/{row['arrived']} "
              f"decisions={row['decisions']} archive_differences={changed}")
    return matched


def compound():
    sys.path.insert(0, str(CODE / "compound_stress"))
    import matrix

    ep = 8000000
    (matrix.ROOT / "rows").mkdir()
    result = matrix.episode(ep)
    assert result[0:2] == (ep, 36) and result[2] > 0
    rows = json.loads((matrix.ROOT / "rows" / f"{ep}.json").read_bytes())["episodes"]
    archive = read_data("compound_stress_3fleet.json")["episodes"]
    def indexed(records):
        return {(r["sc"], r["sensor"], r["arm"]): r for r in records if r["ep"] == ep}
    live, ref = indexed(rows), indexed(archive)
    cells = set(itertools.product(("/".join(sc) for sc in matrix.BSC), matrix.CONDITIONS, matrix.ARMS))
    assert len(rows) == len(cells) == 36 and live.keys() == ref.keys() == cells
    same = sum(row == ref[key] for key, row in live.items())
    items = sum(row["completed_items"] == ref[key]["completed_items"] for key, row in live.items())
    print(f"Compound: seed={ep} rows={len(rows)} scenes={result[2]} "
          f"archive_matches={same}/36 completed_item_matches={items}/36")
    return same == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--strict", action="store_true", help="fail on historical output differences")
    args = parser.parse_args()
    suites = SUITES if args.suite == "all" else (args.suite,)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONHASHSEED="0")
    with tempfile.TemporaryDirectory(prefix="coral-smoke-") as directory:
        work = Path(directory)
        shutil.copyfile(__file__, work / "smoke_runtime.py")
        ignore = shutil.ignore_patterns("*.so", "__pycache__", "scenes", "rows", "online",
                                        "probes", "shards", "traces", "updates", "cache")
        shutil.copytree(CODE, work / "code", ignore=ignore)
        if "fleet" in suites:
            shutil.copytree(ROOT / "checkpoints", work / "checkpoints")
        (work / "data").mkdir()
        for suite, name in zip(SUITES, ("exact_trajectories", "fleet_async_scaling", "compound_stress_3fleet")):
            if suite in suites:
                shutil.copyfile(ROOT / "data" / f"{name}.json", work / "data" / f"{name}.json")
        if "fleet" in suites or "compound" in suites:
            subprocess.run([env.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                            "assignment.cpp", "-o", "libassign.so"], check=True, env=env,
                           cwd=work / "code/fleet_async/fleet_core")
        # The two experiment trees use distinct modules called design and inference.
        differences = []
        for suite in suites:
            func = suite.replace("-", "_")
            cmd = f"import smoke_runtime as s; raise SystemExit(0 if s.{func}() else 42)"
            run = subprocess.run([sys.executable, "-sBu", "-c", cmd], cwd=work, env=env)
            if run.returncode == 42:
                differences.append(suite)
            else:
                run.check_returncode()
        print(f"Runtime checks passed for {', '.join(suites)}. Archive differences: {differences}")
        if args.strict and differences:
            print("Strict archive comparison failed.", file=sys.stderr)
        return 1 if args.strict and differences else 0


if __name__ == "__main__":
    sys.exit(main())
