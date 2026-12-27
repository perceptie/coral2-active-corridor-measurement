"""Within-scene ordering and threshold errors for the recorded first fits.

The cutoffs use the labels of the very cases scored. They are descriptive
minima, not thresholds to deploy or estimates of test error. No controller runs.
"""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPTH = ("0.5x_depth", "nominal", "1.5x_depth", "2x_depth", "3x_depth")
TRANSIENT = ("pixel_flip_2pct", "pixel_flip_5pct", "pixel_flip_10pct",
             "pixel_flip_15pct", "structured_patch_3x3", "structured_patch_e3",
             "structured_patch_5x5", "structured_patch_7x7")
ALL = DEPTH + TRANSIENT + ("view_persistent_3d_mislab",)


def audit_rows(folder):
    index = json.loads((folder.parent / "data/single_bay_metrology.json").read_text())
    raw = index["episode_index"]["rows_by_stage_sensor_method_protocol"]
    expected = {(int(r[0]), sensor): r for sensor in ALL
                for r in raw["held/" + sensor + "/full/B"] if r[1] == "V"}
    assert len(expected) == 1400
    by_seed = defaultdict(dict)
    hashes = defaultdict(set)
    with (folder / "positions.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = int(r["seed"]), r["sensor"]
            row = expected.pop(key)
            dx, dy = float(r["dx_mm"]), float(r["dy_mm"])
            e, lost = math.hypot(dx, dy), int(r["anchor_infeasible"])
            assert lost in (0, 1) and math.isfinite(e)
            assert math.isclose(e, row[8], rel_tol=1e-12, abs_tol=1e-12)
            assert row[9] == lost and r["status"] == row[3] and int(r["lock_view"]) == row[7]
            by_seed[key[0]][key[1]] = (e, lost, dx, dy)
            hashes[key[0]].add(r["scene_sha256"])
    assert not expected and len(by_seed) == 100
    assert all(len(g) == 1 for g in hashes.values())
    assert len(set.union(*hashes.values())) == 100
    assert all(set(g) == set(ALL) for g in by_seed.values())
    return by_seed


def optimum(points):
    # The rule accepts iff e <= t. Process equal radii as a group.
    counts = defaultdict(lambda: [0, 0])
    for e, lost, *_ in points:
        counts[e][lost] += 1
    err = sum(c[0] for c in counts.values())
    best = err  # accept none
    for _, (retained, lost) in sorted(counts.items()):
        err += lost - retained
        best = min(err, best)
    return best


def summarize(groups, detail=None):
    out = dict(rows=0, lost=0, mixed=0, inversions=0, cross_pairs=0,
               reversed_pairs=0, equal_pairs=0, local_errors=0,
               common_errors=optimum([r for g in groups.values() for r in g]))
    for seed, g in sorted(groups.items()):
        yes = [e for e, lose, *_ in g if not lose]
        no = [e for e, lose, *_ in g if lose]
        diff = [y - n for y in yes for n in no]
        minimum = optimum(g)
        assert (minimum > 0) == any(x >= 0 for x in diff)
        out["rows"] += len(g)
        out["lost"] += len(no)
        out["mixed"] += bool(diff)
        out["inversions"] += any(x > 0 for x in diff)
        out["cross_pairs"] += len(diff)
        out["reversed_pairs"] += sum(x > 0 for x in diff)
        out["equal_pairs"] += diff.count(0)
        out["local_errors"] += minimum
        if detail is not None:
            detail.writerow([seed, len(yes), len(no), max(yes, default=""),
                             min(no, default=""), len(diff), sum(x > 0 for x in diff), minimum])
    return out


def calculate(folder):
    data = audit_rows(folder)
    detail = io.StringIO()
    w = csv.writer(detail, lineterminator="\n")
    w.writerow("seed retained lost max_retained_mm min_lost_mm cross_pairs reversed_pairs min_errors".split())
    result = {}
    for label, sensors in (("all", ALL), ("depth", DEPTH), ("transient", TRANSIENT),
                           ("excluding_persistent", DEPTH + TRANSIENT)):
        groups = {s: [row[k] for k in sensors] for s, row in data.items()}
        result[label] = summarize(groups, w if label == "all" else None)
    result["under_6"] = summarize({s: [v for v in row.values() if v[0]<6]
                                   for s,row in data.items()})
    # Repeated estimates get one vote per distinct signed vector in a bay.
    groups = {}
    for seed, row in data.items():
        unique = {(dx, dy): (e, lost) for e, lost, dx, dy in row.values()}
        assert all(unique[dx, dy] == (e, lost) for e, lost, dx, dy in row.values())
        groups[seed] = list(unique.values())
    result["distinct_vectors"] = summarize(groups)
    result["under_6_distinct"] = summarize({s: [v for v in row if v[0]<6]
                                             for s,row in groups.items()})
    return {"radial_by_bay.csv": detail.getvalue(),
            "radial_counts.json": json.dumps(result, indent=2, sort_keys=True) + "\n"}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=HERE)
    cli.add_argument("--output", type=Path, help="Write new summaries here. Otherwise compare them with the input directory.")
    args = cli.parse_args()
    for name, body in calculate(args.input).items():
        if args.output:
            (args.output / name).write_bytes(body.encode())
        else:
            assert (args.input / name).read_bytes() == body.encode(), name
        print("Generated" if args.output else "Verified", name)
