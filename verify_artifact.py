#!/usr/bin/env python3
"""Standalone artifact verifier for CORAL-2.0 (Measurement).

Verifies:
1. SHA256SUMS file integrity across the released repository;
2. Core counts, zero missing cells, zero non-finite entries, and key headline
   metrics across data/{single_bay_metrology,exact_trajectories,fleet_async_scaling,
   compound_stress_3fleet,verified_numbers}.json;
3. Exact online trajectory properties for seeds 1900009 (V/B-1) and 2600000 (B-2);
4. All five symbolic & finite-model proof suites in theory/verify_theory.py.
"""
from __future__ import annotations

import hashlib
import json
import math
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
    assert len(d2["camera_price"]["beliefs"]) == 313
    assert d3["audit"]["rollouts"] == 1800 and d3["audit"]["missing_cells"] == 0
    assert d3["audit"]["tests"] == 855 and d3["audit"]["holm_families"] == 95
    assert vn["audit"]["missing_cells"] == 0 and vn["audit"]["nonfinite_numbers"] == 0

    # Headline single-bay numbers
    ratios = vn["m1_gum_uncertainty"]["calibration_bias_ratio_v1_over_full"]
    assert abs(ratios["pixel_flip_5pct"] - 56.904) < 0.05
    assert abs(ratios["pixel_flip_10pct"] - 73.799) < 0.05

    d3x = d1["protocol_B"]["3x_depth"]["arms"]
    assert d3x["full"]["retrieved"] == 247 and d3x["robust"]["retrieved"] == 192

    chain = d1["chained"]["arms"]
    assert chain["full"]["retrieved"] == 46 and chain["no_dag"]["retrieved"] == 0

    # Exact online trajectories
    t_v = dt["trajectories"]["V"]
    t_b1 = dt["trajectories"]["B-1"]
    t_b2 = dt["trajectories"]["B-2"]
    assert t_v["seed"] == 1900009 and t_b1["seed"] == 1900009 and t_b2["seed"] == 2600000
    assert t_v["frame0_sha256"] == t_b1["frame0_sha256"]
    assert t_v["views"] == 4 and t_v["clears"] == 0 and t_b1["views"] == 9 and t_b1["clears"] == 1
    assert t_b2["views"] == 6 and t_b2["clears"] == 2 and t_b2["final_status"] == "retrieved"

    # Fleet & async
    sc36 = d2["results"]["scale"]["36x96"]["methods"]
    assert abs(sc36["PipeMatch"]["host_latency"]["mean_ms"] - 2.325) < 0.01
    assert abs(sc36["CORAL-v1"]["host_latency"]["mean_ms"] - 24.457) < 0.01
    al = d2["lease_matrix_counts"]["all_leases"]
    assert al["episodes"] == 2250 and al["physical_starts"] == 100324
    assert al["stale_executions"] == 0 and al["stale_linked_collisions_instabilities"] == 0
    assert al["net_updates"] == 395620 and al["direct_revision_max_robots"] == 3

    # Compound stress
    u_tot = vn["m3_compound_3fleet"]["totals_by_arm"]["unified"]
    assert u_tot["stale_executions"] == 0 and u_tot["stale_linked_events"] == 0 and u_tot["physical_starts"] == 20066
    dyn5 = d3["cells"]["MA-Het/Balanced/dynamic"]["flip5_async"]["contrasts"]
    dynp = d3["cells"]["MA-Het/Balanced/dynamic"]["patch5_async"]["contrasts"]
    assert abs(dyn5["unified_minus_baseline"]["retrieval_pct"]["mean"] - 31.65) < 0.02
    assert abs(dynp["unified_minus_baseline"]["retrieval_pct"]["mean"] - 33.63) < 0.02
    return d1["audit"]["total"] + d2["verification"]["attempts"] + d3["audit"]["rollouts"]


def check_theory() -> dict:
    r = subprocess.run(
        [sys.executable, str(ROOT / "theory/verify_theory.py")],
        cwd=str(ROOT / "theory"),
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads((ROOT / "theory/theory_verification_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "PASS" and rep["suites_passed"] == 5
    return rep


def main() -> int:
    n_files = check_sha256sums()
    print(f"[PASS] SHA256SUMS verified ({n_files} files)")
    n_rec = check_datasets()
    print(f"[PASS] Benchmark datasets & exact trajectories verified ({n_rec:,} records + 313 beliefs, 0 non-finite)")
    rep = check_theory()
    print(f"[PASS] Formal proof verification suites ({rep['suites_passed']}/{rep['suites_total']} PASS)")
    print("ALL ARTIFACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
