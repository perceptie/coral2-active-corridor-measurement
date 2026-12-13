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


def check_radius(inputs, results):
    public = json.loads((DATA / "single_bay_metrology.json").read_text())
    episodes = public["episode_index"]["rows_by_stage_sensor_method_protocol"]
    key = lambda r: (r[0], r[3])
    cal = grouped(inputs["calibration"], key)
    held = grouped(inputs["evaluation"], key)
    count = 0
    for sensor, methods in results.items():
        for policy, recorded in methods.items():
            first, second = cal[sensor, policy], held[sensor, policy]
            unique(first, 180, lambda r: (r[1], r[2]))
            unique(second, 300, lambda r: (r[1], r[2]))
            delta = np.mean([r[4:] for r in first], axis=0)
            b = np.linalg.norm(delta)
            variances = []
            for r in second:
                if r[2] == "D":
                    continue
                assert len(r[5]) == 13
                xy = [p for p in r[5] if p is not None]
                if len(xy) >= 2:
                    variances.append(np.var(xy, axis=0, ddof=1).sum())
            sv = math.sqrt(np.mean(variances))
            sz = math.sqrt(np.mean([r[4] for r in second]))
            radius = 2 * math.sqrt(sv**2 + sz**2 + 15**2 / 12 + b**2)
            array = episodes[f"held/{sensor}/{policy}/B"]
            assert {(r[0], r[1]) for r in array} == {(r[1], r[2]) for r in second}
            err = [r[8] for r in array]
            assert len(err) == 300
            for field, value in (("calibration_bias_mm", b), ("u_A_mm", sv),
                                 ("depth_xy_mm", sz), ("U95_mm", radius),
                                 ("median_mm", np.median(err)), ("p95_mm", np.percentile(err, 95))):
                assert math.isclose(value, recorded[field], rel_tol=1e-10, abs_tol=1e-10), (
                    sensor, policy, field, value, recorded[field])
            assert sum(e <= radius for e in err) == recorded["covered"]
            count += 1
    assert count == 21
    print("[PASS] First-fit bias, dispersion, projected depth, radius and coverage in 21 cells")


def check_trials(inputs, results):
    key = lambda r: (r[0], r[2])
    fixed, online = [grouped(inputs[k], key) for k in ("fixed", "online")]
    count = 0
    for condition, expected in results.items():
        for regime, label in (("V", "clear"), ("B", "blocked")):
            a, b = fixed[condition, regime], online[condition, regime]
            for group in (a, b):
                unique(group, 60, lambda r: r[1])
            assert {x[1] for x in a} == {x[1] for x in b}
            for name, rows, numerator, denominator, strict in (
                ("fixed_lock_all_cameras", a, 2, 1, False),
                ("fixed_lock_lr_active", a, 4, 3, False),
                ("online_lr_active", b, 2, 1, False),
                ("strict_previous_guard_lock", b, 2, 1, True),
            ):
                frames = [t for r in rows for t in r[-1] if not strict or t[3]]
                value = expected[label][name]
                assert sum(t[numerator] for t in frames) == value["hits"]
                assert sum(t[denominator] for t in frames) == value["opportunities"]
                count += 1
    assert count == 48
    print("[PASS] 48 fixed-registration and online evidence counts")


def check_timing(results):
    samples = read("scheduler_calls")
    unique(samples, 1500, lambda r: tuple(r[:4]))
    groups = grouped(samples, lambda r: (r[0], r[1]))
    total = 0
    for size in results["sizes"]:
        for policy, n in (("PipeMatch", 50), ("CORAL-v1", 250)):
            block = groups[size, policy]
            assert len(block) == n
            times = np.array([ns for r in block for ns in r[-1]])
            ref = results["results"][size]["methods"][policy]["host_latency"]
            assert len(times) == ref["decisions"] and (times > 0).all()
            assert math.isclose(times.mean() * 1e-6, ref["mean_ms"], rel_tol=1e-12)
            assert math.isclose(np.percentile(times, 95) * 1e-6, ref["p95_ms"], rel_tol=1e-12)
            total += len(times)
    assert total == 430936
    print(f"[PASS] Pooled means and 95th percentiles from {total:,} scheduler calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Python assertions must be enabled")
    summary = json.loads((DATA / "verified_numbers.json").read_text())
    measurements = read("registration_inputs")
    check_radius(measurements, summary["m1_gum_uncertainty"]["conditions"])
    check_trials(measurements, summary["m1_calibration"]["fixed_lock_and_online"])
    check_timing(summary["m2_scaling_5pt"])
