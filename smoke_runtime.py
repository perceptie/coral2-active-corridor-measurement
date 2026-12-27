"""Compare fresh CPU simulations to the published non-timing results in a disposable copy."""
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

if not __debug__:
    raise RuntimeError("Run without -O or PYTHONOPTIMIZE to preserve the runtime checks.")


def read_data(name):
    return json.loads((ROOT / "data" / name).read_bytes())


def online_record(trace):
    """Remove only the annotations added by trajectories.annotate after execution."""
    raw = {k: v for k, v in trace.items()
           if k not in ("initial_bodies", "recorded_online_sha256", "camera_ids")}
    raw["steps"] = []
    for i, step in enumerate(trace["steps"]):
        assert step["step"] == i
        entry = {k: v for k, v in step.items()
                 if k not in ("step", "last_view", "push", "rebind_error_m",
                              "commanded_grasp_sweep", "illustrative_blocked_sweep")}
        if step["frame"] is not None:
            cam = {k: v for k, v in step["frame"]["camera"].items()
                   if k not in ("pos", "lookat", "fov", "focal_px", "right_up_forward")}
            entry["frame"] = dict(step["frame"], camera=cam)
        raw["steps"].append(entry)
    assert trace["camera_ids"] == [s["frame"]["camera"]["view"] for s in raw["steps"]
                                    if s["frame"] is not None]
    return raw


def recorded_chain(ev, label, trace):
    """Apply archived commands to fresh physics, separately from policy evaluation."""
    scene, sku, _ = ev.load_scene("chain", trace["seed"])
    cfg = ev.config("nominal")
    env = ev.Env(cfg, mode="observe_clear_grasp")
    env.cache = {}
    belief, _ = ev.build("full", cfg, sku, "B")
    with ev.shape_physics():
        with patch.object(ev.ex, "belief_for", lambda *args: belief):
            env.initialize(scene, trace["seed"], "nominal", 0, 0)
        last_seen = 0
        for step in trace["steps"]:
            assert env.status == "active" and env.elapsed == step["elapsed_before_s"]
            assert ev.pack(asdict(env._scene)) == ev.pack(step["scene_before"])
            assert (step["frame"] is not None) == (env.views != last_seen)
            if step["frame"] is not None:
                assert ev.pack(ev.observe_record(env, belief)) == ev.pack(step["frame"])
                last_seen = env.views
            _, _, _, _, info = env.step(step["action"])
            assert ev.pack(info) == ev.pack(step["info"])
            assert ev.pack(asdict(env._scene)) == ev.pack(step["scene_after"])
            assert env.status == step["status"] and env.elapsed == step["elapsed_after_s"]
    assert (env.status, env.views, env.clears) == (trace["final_status"], trace["views"], trace["clears"])
    print(f"{label} recorded commands only: {len(trace['steps'])} actions, {env.status}")


def single_bay():
    sys.path.insert(0, str(CODE / "perception_clearing"))
    import evaluate as ev

    artifact = read_data("exact_trajectories.json")
    traces, selection = artifact["trajectories"], artifact["selection"]
    summary = read_data("single_bay_metrology.json")
    index = summary["episode_index"]
    meta = summary["trajectories"]
    assert meta["selection"] == selection and meta["sha256"] == ev.sha(ev.pack(artifact))
    pair, chain = selection["pair_lowest_seed"], selection["chain_lowest_seed"]
    assert pair == min(selection["pair_eligible_seeds"]) and pair in ev.SPLITS["held"]
    assert chain == min(selection["chain_eligible_seeds"]) and chain in ev.SPLITS["chain"]
    assert selection["failure_seed"] == min(ev.SPLITS["chain"]) == 2600000 != chain
    assert traces["V"]["frame0_sha256"] == traces["B-1"]["frame0_sha256"]
    assert traces["B-2"]["verified_second_strokes"] == 1
    cases = (("V", "held", pair, "V", "retrieved", 0), ("B-1", "held", pair, "B", "retrieved", 1),
             ("B-2", "chain", chain, None, "retrieved", 2),
             ("B-2-failure", "chain", 2600000, None, "aborted", 4))
    assert set(traces) == set(meta["recorded_sha256"]) == {c[0] for c in cases}
    matched = True
    for label, stage, seed, regime, status, clears in cases:
        scene, sku, reg = ev.load_scene(stage, seed, regime)
        sensor = "nominal" if stage == "chain" else "structured_patch_5x5"
        ref = online_record(traces[label])
        digest = meta["recorded_sha256"][label]
        assert ev.sha(ev.pack(ref)) == traces[label]["recorded_online_sha256"] == digest
        assert (ref["seed"], ref["stage"], ref["regime"], ref["sensor"]) == (seed, stage, reg, sensor)
        assert (ref["final_status"], ref["clears"]) == (status, clears)
        records = index["rows_by_stage_sensor_method_protocol"][f"{stage}/{sensor}/full/B"]
        expected, = [values for values in records if values[:2] == [seed, reg]]
        columns = index["columns"]
        assert len(expected) == len(columns) == len(set(columns)) == 12
        with ev.shape_physics() if stage == "chain" else nullcontext():
            row, trace = ev.episode(stage, scene, sku, reg, seed, sensor, "full", "B", {}, True)
        assert trace["initial"] == ref["initial"]
        assert trace["frame0_sha256"] == ref["frame0_sha256"]
        assert trace["steps"] and trace["final_status"] != "active"
        assert row["online_sha256"] == ev.sha(ev.pack(trace))
        if stage == "held":
            assert row["success"] and row["clears"] == (label == "B-1")
        changed = [k for k, v in zip(columns, expected) if ev.pack(row[k]) != ev.pack(v)]
        same = row["online_sha256"] == digest and not changed
        matched &= same
        print(f"{label} online: seed={seed} status={row['status']} views={row['views']} "
              f"clears={row['clears']} sha256={row['online_sha256']} "
              f"index_differences={changed} archive_match={same}")
        if not same:
            for i, (live, old) in enumerate(zip(trace["steps"], ref["steps"])):
                if ev.pack(live["action"]) != ev.pack(old["action"]):
                    print(f"  first different action [{i}]: {live['action']} vs {old['action']}")
                    break
        if stage == "chain":
            recorded_chain(ev, label, ref)
    return matched


def fleet_comparison(data, group, cell, row):
    """Match published scalars by weight and held-out episode, excluding host measurements."""
    name, ep = row["method"], row["ep"]
    ref = data["raw"][group][cell][name]
    weights = data["results"][group][cell]["methods"][name]["train_seeds"]
    first, last = data["design"]["heldout"]
    assert len(set(weights)) == len(weights) and first <= ep <= last and last - first == 49
    weight, episode = weights.index(row["train_seed"]), ep - first
    metrics = set("retrieved arrived throughput retrieval_pct awar awar_pct revisions_per_episode "
                  "decisions makespan throughput_per_robot".split())
    timing = {"latency_mean_ms", "latency_p95_ms", "dispatch_s_per_episode"}
    observed = dict(row, throughput_per_robot=row["throughput"] / row["n"])
    if name not in ("CORAL-v1", "HeteroMRTA-RL"):
        metrics.update(("hedge_depart", "hedge_hit", "hedge_miss", "hedge_unresolved"))
        timing.add("compute_with_posterior_ms")
    if group == "radio":
        metrics.update("physical_starts stale_executions stale_linked_collisions_instabilities "
                       "all_collisions_instabilities net_updates direct_robot_updates "
                       "cascaded_robot_updates one_hop_robot_updates one_hop_live_robot_updates "
                       "sent dropped lease_aborts aborted_epoch wasted_trips direct_revision_radius_pct "
                       "direct_revision_max_robots cascaded_revision_radius_pct cascaded_revision_max_pct "
                       "one_hop_max_robots one_hop_live_max_robots".split())
        timing.update(("batch_mean_ms", "batch_p95_ms"))
        for key in ("live_swap", "expired", "other_one_hop", "intent", "local"):
            metrics.add("revisions_" + key)
            observed["revisions_" + key] = row["revision_triggers"].get(key, 0)
    assert set(ref) == metrics | timing, (name, set(ref) ^ (metrics | timing))
    changed = []
    for key in sorted(metrics):
        assert len(ref[key]) == len(weights) and all(len(v) == 50 for v in ref[key])
        value = ref[key][weight][episode]
        assert math.isfinite(observed[key]) and math.isfinite(value)
        if observed[key] != value:
            changed.append(key)
    return len(metrics), changed


def fleet():
    sys.path.insert(0, str(CODE / "fleet_async"))
    import sync
    from check_inputs import verify_weights
    from radio_audit import radio_episode

    sc, ep = sync.BSC[0], 8000000
    data = read_data("fleet_async_scaling.json")
    print("Verified checkpoints:", len(verify_weights(data["environment"])))
    sync.init()
    assert ep == data["design"]["heldout"][0] and sc == ("SA-Het", "Balanced", "batch")
    matched = True
    for name in ("PipeMatch", "HybMatch", "CORAL-v1", "HeteroMRTA-RL", "Balanced", "Naive-Async"):
        group, cell = "main", "/".join(sc)
        if name in ("Balanced", "Naive-Async"):
            group, cell = "radio", cell + "@3s/15%"
            row = radio_episode(sc, ep, name, point=(3., .15))
            assert (row["delay"], row["drop"]) == (3., .15)
            assert row["physical_starts"] > 0 and row["direct_revision_max_robots"] <= 3
        elif name in ("PipeMatch", "HybMatch"):
            row = sync.pipeline(sc, ep, name, 101 if name == "HybMatch" else 0)
        else:
            row = sync.baseline(sc, ep, name, 101)
        assert row["sc"] == "/".join(sc) and row["ep"] == ep
        assert row["method"] == name and (row["n"], row["m"]) == (9, 18)
        assert row["train_seed"] == (101 if name in ("HybMatch", "CORAL-v1", "HeteroMRTA-RL") else 0)
        assert 0 <= row["retrieved"] <= row["arrived"] == 18
        assert row["decisions"] > 0
        assert math.isclose(row["throughput"], 60 * row["retrieved"] / row["makespan"])
        count, changed = fleet_comparison(data, group, cell, row)
        matched &= not changed
        print(f"{name}: retrieved={row['retrieved']}/{row['arrived']} "
              f"decisions={row['decisions']} fields={count} archive_differences={changed}")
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
        sample = [r for r in records if r["ep"] == ep]
        index = {(r["sc"], r["sensor"], r["arm"]): r for r in sample}
        assert len(index) == len(sample), "Duplicate compound keys"
        return index
    live, ref = indexed(rows), indexed(archive)
    cells = set(itertools.product(("/".join(sc) for sc in matrix.BSC), matrix.CONDITIONS, matrix.ARMS))
    assert len(archive) == 1800 and len(rows) == len(cells) == 36 and live.keys() == ref.keys() == cells
    for key in sorted(cells):
        if live[key] != ref[key]:
            changed = sorted(k for k in live[key].keys() | ref[key].keys()
                             if k not in live[key] or k not in ref[key] or live[key][k] != ref[key][k])
            print(f"  {key}: archive_differences={changed}")
    same = sum(row == ref[key] for key, row in live.items())
    items = sum(row["completed_items"] == ref[key]["completed_items"] for key, row in live.items())
    print(f"Compound: seed={ep} rows={len(rows)} scenes={result[2]} "
          f"archive_matches={same}/36 completed_item_matches={items}/36")
    return same == len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--strict", action="store_true", help="fail on any sampled non-timing output difference")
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
        for suite, name in (("single-bay", "exact_trajectories"), ("single-bay", "single_bay_metrology"),
                            ("fleet", "fleet_async_scaling"), ("compound", "compound_stress_3fleet")):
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
        print(f"Executed {', '.join(suites)}. Archive differences: {differences}")
        if args.strict and differences:
            print("Strict archive comparison failed.", file=sys.stderr)
        return 1 if args.strict and differences else 0


if __name__ == "__main__":
    sys.exit(main())
