#!/usr/bin/env python3
"""Standalone artifact verifier for CORAL-2.0 (Measurement).

Verifies:
1. SHA256SUMS file integrity across the released repository;
2. Core counts, zero missing cells, zero non-finite entries, and key headline
   metrics across data/{single_bay_metrology,exact_trajectories,fleet_async_scaling,
   compound_stress_3fleet,verified_numbers}.json;
3. Archived trajectory properties for seeds 1900009 (V/B-1) and 2600002/2600000 (B-2 success/abort);
4. Paired inference, measurement diagnostics, physical path tests at first estimates and
   reflected estimates, observed histories and regenerated tables.
5. All five symbolic & finite-model proof suites in theory/verify_theory.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_finite(obj, ctx: str = "") -> int:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite float at {ctx}: {obj}")
        return 0
    if isinstance(obj, dict):
        return sum(check_finite(v, f"{ctx}.{k}") for k, v in obj.items())
    if isinstance(obj, list):
        return sum(check_finite(v, f"{ctx}[{i}]") for i, v in enumerate(obj))
    return 0


def check_sha256sums() -> int:
    sums_path = ROOT / "SHA256SUMS"
    assert sums_path.exists(), "SHA256SUMS not found"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.exists(), f"Missing file in SHA256SUMS: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        checked += 1
    return checked


def check_datasets():
    d1 = json.loads((ROOT / "data/single_bay_metrology.json").read_text(encoding="utf-8"))
    dt = json.loads((ROOT / "data/exact_trajectories.json").read_text(encoding="utf-8"))
    d2 = json.loads((ROOT / "data/fleet_async_scaling.json").read_text(encoding="utf-8"))
    d3 = json.loads((ROOT / "data/compound_stress_3fleet.json").read_text(encoding="utf-8"))
    vn = json.loads((ROOT / "data/verified_numbers.json").read_text(encoding="utf-8"))

    for name, obj in [("single_bay", d1), ("trajectories", dt), ("fleet_async", d2), ("compound", d3), ("verified", vn)]:
        check_finite(obj, name)

    # Record counts
    assert d1["audit"]["total"] == 37320 and d1["audit"]["distinct_cells"] == 151
    assert d1["audit"]["missing_cells"] == 0 and d1["audit"]["nonfinite_numbers"] == 0
    assert d2["verification"]["attempts"] == 20050 and d2["verification"]["missing_cells"] == 0
    assert len(d2["camera_price"]["beliefs"]) == 301
    assert d3["audit"]["rollouts"] == 1800 and d3["audit"]["missing_cells"] == 0
    assert d3["audit"]["tests"] == 855 and d3["audit"]["holm_families"] == 95
    assert vn["audit"]["missing_cells"] == 0 and vn["audit"]["nonfinite_numbers"] == 0

    # Headline single-bay numbers
    ratios = vn["m1_gum_uncertainty"]["calibration_bias_ratio_v1_over_full"]
    assert abs(ratios["pixel_flip_5pct"] - 47.00975212159346) < 1e-10
    assert abs(ratios["pixel_flip_10pct"] - 58.08979435115378) < 1e-10

    d3x = d1["protocol_B"]["3x_depth"]["arms"]
    assert d3x["full"]["retrieved"] == 246 and d3x["robust"]["retrieved"] == 181

    chain = d1["chained"]["arms"]
    assert chain["full"]["retrieved"] == 44 and chain["no_dag"]["retrieved"] == 0

    # Archived online recordings
    t_v = dt["trajectories"]["V"]
    t_b1 = dt["trajectories"]["B-1"]
    t_b2 = dt["trajectories"]["B-2"]
    assert t_v["seed"] == 1900009 and t_b1["seed"] == 1900009 and t_b2["seed"] == 2600002
    failure = dt["trajectories"]["B-2-failure"]
    assert (failure["seed"], failure["views"], failure["clears"], failure["final_status"]) == (2600000, 7, 4, "aborted")
    assert sha256_file(ROOT / "data/exact_trajectories.json") == d1["trajectories"]["sha256"]
    assert t_v["frame0_sha256"] == t_b1["frame0_sha256"]
    assert t_v["views"] == 4 and t_v["clears"] == 0 and t_b1["views"] == 9 and t_b1["clears"] == 1
    assert t_b2["views"] == 6 and t_b2["clears"] == 2 and t_b2["final_status"] == "retrieved"

    # Fleet & async
    sc36 = d2["results"]["scale"]["36x96"]["methods"]
    assert abs(sc36["PipeMatch"]["host_latency"]["mean_ms"] - 1.4329363181550911) < 1e-12
    assert abs(sc36["CORAL-v1"]["host_latency"]["mean_ms"] - 23.8381034691487) < 1e-12
    al = d2["lease_matrix_counts"]["all_leases"]
    assert al["episodes"] == 2250 and al["physical_starts"] == 101965
    assert al["stale_executions"] == 0 and al["stale_linked_collisions_instabilities"] == 0
    assert al["net_updates"] == 390402 and al["direct_revision_max_robots"] == 3

    # Compound stress
    u_tot = vn["m3_compound_3fleet"]["totals_by_arm"]["unified"]
    assert u_tot["stale_executions"] == 0 and u_tot["stale_linked_events"] == 0 and u_tot["physical_starts"] == 19930
    dyn5 = d3["cells"]["MA-Het/Balanced/dynamic"]["flip5_async"]["contrasts"]
    dynp = d3["cells"]["MA-Het/Balanced/dynamic"]["patch5_async"]["contrasts"]
    assert abs(dyn5["unified_minus_baseline"]["retrieval_pct"]["mean"] - 31.35) < 0.005
    assert abs(dynp["unified_minus_baseline"]["retrieval_pct"]["mean"] - 35.34) < 0.005
    return d1["audit"]["total"] + d2["verification"]["attempts"] + d3["audit"]["rollouts"]


def check_positions():
    """Match every Full evaluation V record to the released position history."""
    raw = json.loads((ROOT / "data/single_bay_metrology.json").read_text())
    index = raw["episode_index"]["rows_by_stage_sensor_method_protocol"]
    entries = [(sensor, row) for sensor in raw["protocol_B"]
               for row in index[f"held/{sensor}/full/B"] if row[1] == "V"]
    rows = {(sensor, row[0]): row for sensor, row in entries}
    assert len(entries) == len(rows) == 1400
    scenes = {}
    core = ("pixel_flip_5pct", "pixel_flip_10pct", "structured_patch_e3", "structured_patch_5x5")
    interventions = dict.fromkeys(core, 0)
    guarded_losses = recovered = 0
    with (ROOT / "supplementary/positions.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            seed, sensor = int(r["seed"]), r["sensor"]
            z = rows.pop((sensor, seed))
            assert scenes.setdefault(seed, r["scene_sha256"]) == r["scene_sha256"]
            assert math.isclose(math.hypot(float(r["dx_mm"]), float(r["dy_mm"])), z[8],
                                rel_tol=1e-12, abs_tol=1e-12)
            assert (int(r["lock_view"]), int(r["anchor_infeasible"]), r["status"]) == (z[7], z[9], z[3])
            assert int(r["clears"]) == z[5] and (r["first_closed"] or None) == (str(z[6]) if z[6] else None)
            if sensor in core:
                assert z[6] is None
                if z[5]:
                    assert z[5] == 1 and z[9] and z[3] != "retrieved" and r["clear_reasons"] == "search_budget"
                    interventions[sensor] += 1
                if z[9]:
                    guarded_losses += int(r["first_guarded"])
                    recovered += int(z[3] == "retrieved")
                    assert (z[3] == "retrieved") == (r["first_guarded"] == "0")
    assert not rows and len(scenes) == 100
    assert list(interventions.values()) == [14, 14, 8, 6] and (guarded_losses, recovered) == (64, 2)
    print("[PASS] 1,400 position histories, 42 budget-triggered pushes in four transient conditions")


def check_theory() -> dict:
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for src in ("verify_theory.py", "formal_proofs.md"):
            shutil.copyfile(ROOT / "theory" / src, work / src)
        subprocess.run([sys.executable, "-B", "verify_theory.py"], cwd=work,
                       stdout=subprocess.DEVNULL, check=True)
        rep = json.loads((work / "theory_verification_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "PASS" and rep["suites_passed"] == 5
    return rep


def main() -> int:
    if not __debug__:
        raise RuntimeError("Re-run without Python optimization so checks are enabled")
    n_files = check_sha256sums()
    print(f"[PASS] SHA256SUMS verified ({n_files} files)")
    subprocess.run([sys.executable, "-B", str(ROOT / "supplementary/verify_numbers.py"), "--check"],
                   cwd=ROOT, check=True)
    n_rec = check_datasets()
    check_positions()
    print(f"[PASS] Archived datasets & recorded trajectories verified ({n_rec:,} records + 301 beliefs, 0 non-finite)")
    subprocess.run([sys.executable, "-B", str(ROOT / "supplementary/audit_pairs.py"), "--check"],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "supplementary/audit_diagnostics.py")],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "supplementary/audit_article.py"), "--include-geometry"],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-B", str(ROOT / "supplementary/audit_actions.py")],
                   cwd=ROOT, check=True)
    rep = check_theory()
    print(f"[PASS] Symbolic and finite-model suites ({rep['suites_passed']}/{rep['suites_total']} PASS)")
    print("ALL ARTIFACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
