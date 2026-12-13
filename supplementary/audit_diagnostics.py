"""Independently recompute the radius, eligible evidence and pooled scheduler times.

Run from a release checkout. Input tables are compact projections of archived
measurements. Units are mm, squared mm, and ns. See REPRODUCIBILITY.md.
"""
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
CAL = {*range(1800000, 1800030), *range(1850000, 1850030)}
HELD = set(range(1900000, 1900100))
SENSORS = {"nominal", "2x_depth", "pixel_flip_5pct", "pixel_flip_10pct",
           "structured_patch_e3", "structured_patch_5x5", "view_persistent_3d_mislab"}
TRIAL_SENSORS = SENSORS - {"view_persistent_3d_mislab"}
POLICIES = {"v1", "robust", "full"}


def grouped(records, key):
    result = defaultdict(list)
    for row in records:
        result[key(row)].append(row)
    return result


def read(name):
    with gzip.open(HERE / (name + ".json.gz"), "rt") as stream:
        return json.load(stream)


def unique(rows, n, key):
    assert len(rows) == len({key(r) for r in rows}) == n


def check_radius(inputs, results, public):
    episodes = public["episode_index"]["rows_by_stage_sensor_method_protocol"]
    assert set(results) == SENSORS and all(set(block) == POLICIES for block in results.values())
    assert set(public["metadata"]["splits"]["cal"]) == CAL
    assert set(public["metadata"]["splits"]["held"]) == HELD
    key = lambda r: (r[0], r[3])
    cal = grouped(inputs["calibration"], key)
    held = grouped(inputs["evaluation"], key)
    assert set(cal) == set(held) == {(s, p) for s in SENSORS for p in POLICIES}
    count = 0
    for sensor, methods in results.items():
        for policy, recorded in methods.items():
            first, second = cal[sensor, policy], held[sensor, policy]
            unique(first, 180, lambda r: (r[1], r[2]))
            unique(second, 300, lambda r: (r[1], r[2]))
            assert {(r[1], r[2]) for r in first} == {(s, g) for s in CAL for g in "DVB"}
            assert {(r[1], r[2]) for r in second} == {(s, g) for s in HELD for g in "DVB"}
            calibration_rows = episodes[f"cal/{sensor}/{policy}/B"]
            unique(calibration_rows, 180, lambda r: (r[0], r[1]))
            expected = {(r[0], r[1]): r[8] for r in calibration_rows}
            for r in first:
                assert len(r) == 6 and math.isclose(math.hypot(*r[4:]), expected[r[1], r[2]],
                                                   rel_tol=1e-12, abs_tol=1e-12)
            delta = np.mean([r[4:] for r in first], axis=0)
            b = np.linalg.norm(delta)
            assert np.allclose(delta, recorded["calibration_bias_xy_mm"], rtol=1e-10, atol=1e-10)
            variances = []
            proposals = 0
            for r in second:
                assert len(r[5]) == 13 and math.isfinite(r[4]) and r[4] >= 0
                if r[2] == "D":
                    continue
                xy = [p for p in r[5] if p is not None]
                if len(xy) >= 2:
                    proposals += len(xy)
                    variances.append(np.var(xy, axis=0, ddof=1).sum())
            assert len(variances) == recorded["repeatability"]["n_scenes"]
            assert proposals == recorded["repeatability"]["n_proposals"]
            sv = math.sqrt(np.mean(variances))
            sz = math.sqrt(np.mean([r[4] for r in second]))
            radius = 2 * math.sqrt(sv**2 + sz**2 + 15**2 / 12 + b**2)
            array = episodes[f"held/{sensor}/{policy}/B"]
            assert {(r[0], r[1]) for r in array} == {(r[1], r[2]) for r in second}
            err = [r[8] for r in array]
            assert len(err) == recorded["n"] == 300 and recorded["calibration_n"] == 180
            for field, value in (("calibration_bias_mm", b), ("u_A_mm", sv),
                                 ("depth_xy_mm", sz), ("U95_mm", radius),
                                 ("quantization_mm", 15 / math.sqrt(12)), ("u_c_mm", radius / 2),
                                 ("u_B_mm", math.sqrt(sz**2 + 15**2 / 12 + b**2)),
                                 ("median_mm", np.median(err)), ("p95_mm", np.percentile(err, 95))):
                assert math.isclose(value, recorded[field], rel_tol=1e-10, abs_tol=1e-10), (
                    sensor, policy, field, value, recorded[field])
                assert recorded[field] == public["uncertainty"][sensor][policy][field]
            assert sum(e <= radius for e in err) == recorded["covered"]
            assert recorded["covered"] == public["uncertainty"][sensor][policy]["covered"]
            assert math.isclose(recorded["coverage"], recorded["covered"] / len(err), rel_tol=1e-12)
            count += 1
    assert count == 21
    print("[PASS] First-fit bias, dispersion, projected depth, radius and coverage in 21 cells")


def check_trials(inputs, results, public):
    key = lambda r: (r[0], r[2])
    fixed, online = [grouped(inputs[k], key) for k in ("fixed", "online")]
    assert set(results) == TRIAL_SENSORS
    assert set(fixed) == {(s, g) for s in TRIAL_SENSORS for g in "VB"}
    assert set(online) == {(s, g) for s in SENSORS for g in "VB"}
    for block in [*fixed.values(), *online.values()]:
        unique(block, 60, lambda r: r[1])
        assert {r[1] for r in block} == CAL
    count = 0
    for condition, expected in results.items():
        for regime, label in (("V", "clear"), ("B", "blocked")):
            a, b = fixed[condition, regime], online[condition, regime]
            for r in a:
                assert len(r[-1]) == len({t[0] for t in r[-1]})
                for view, trials, hits, active, active_hits in r[-1]:
                    assert 0 <= view < 13 and 0 <= active_hits <= active <= trials
                    assert active_hits <= hits <= trials
            for r in b:
                for _, trials, hits, prior in r[-1]:
                    assert 0 <= hits <= trials and type(prior) is bool
            for name, rows, numerator, denominator, strict in (
                ("fixed_lock_all_cameras", a, 2, 1, False),
                ("fixed_lock_lr_active", a, 4, 3, False),
                ("online_lr_active", b, 2, 1, False),
                ("strict_previous_guard_lock", b, 2, 1, True),
            ):
                frames = [[t for t in r[-1] if not strict or t[3]] for r in rows]
                hits = [sum(t[numerator] for t in row) for row in frames]
                trials = [sum(t[denominator] for t in row) for row in frames]
                for value in (expected[label][name], public["calibration"][condition][label][name]):
                    assert sum(hits) == value["hits"] and sum(trials) == value["opportunities"]
                    assert sum(x > 0 for x in hits) == value["any_hit_seeds"]
                    assert sum(x > 0 for x in trials) == value["contributing_seeds"]
                count += 1
    assert count == 48
    print("[PASS] 48 fixed-registration and online evidence counts")


def check_timing(results):
    fleet = json.loads((DATA / "fleet_async_scaling.json").read_text())
    sizes = [f"{n}x{m}" for n, m in fleet["design"]["scale_sizes"]]
    assert results["sizes"] == sizes == ["6x12", "9x18", "15x30", "24x48", "36x96"]
    weights = {"PipeMatch": [0], "CORAL-v1": [101, 202, 303, 404, 505]}
    assert fleet["design"]["weights"]["CORAL-v1"] == weights["CORAL-v1"]
    samples = read("scheduler_calls")
    unique(samples, 1500, lambda r: tuple(r[:4]))
    groups = grouped(samples, lambda r: (r[0], r[1]))
    assert set(groups) == {(s, p) for s in sizes for p in weights}
    total = 0
    expected_total = 0
    for size in sizes:
        for policy, seeds in weights.items():
            block = groups[size, policy]
            assert {(r[2], r[3]) for r in block} == {(e, s) for e in range(8000000, 8000050) for s in seeds}
            raw = fleet["raw"]["scale"][size][policy]
            for field in ("decisions", "latency_mean_ms", "latency_p95_ms"):
                assert np.shape(raw[field]) == (len(seeds), 50)
            for _, _, ep, seed, durations in block:
                i, j = seeds.index(seed), ep - 8000000
                assert len(durations) == raw["decisions"][i][j] > 0
                assert all(type(x) is int and x > 0 for x in durations)
                for field, value in (("latency_mean_ms", np.mean(durations)),
                                     ("latency_p95_ms", np.percentile(durations, 95))):
                    assert math.isclose(value * 1e-6, raw[field][i][j], rel_tol=1e-12, abs_tol=1e-12)
            expected_total += sum(map(sum, raw["decisions"]))
            times = np.array([ns for r in block for ns in r[-1]])
            ref = results["results"][size]["methods"][policy]["host_latency"]
            assert ref == fleet["results"]["scale"][size]["methods"][policy]["host_latency"]
            assert len(times) == ref["decisions"] and (times > 0).all()
            assert math.isclose(times.mean() * 1e-6, ref["mean_ms"], rel_tol=1e-12)
            assert math.isclose(np.percentile(times, 95) * 1e-6, ref["p95_ms"], rel_tol=1e-12)
            total += len(times)
    assert total == expected_total
    print(f"[PASS] Pooled means and 95th percentiles from {total:,} scheduler calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    summary = json.loads((DATA / "verified_numbers.json").read_text())
    measurements = read("registration_inputs")
    single = json.loads((DATA / "single_bay_metrology.json").read_text())
    check_radius(measurements, summary["m1_gum_uncertainty"]["conditions"], single)
    check_trials(measurements, summary["m1_calibration"]["fixed_lock_and_online"], single)
    check_timing(summary["m2_scaling_5pt"])
