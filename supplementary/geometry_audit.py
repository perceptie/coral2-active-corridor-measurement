"""Re-evaluate the first registered pose without selecting or executing actions.

Reconstruct each V scene from its public seed, verify the original scene hash,
then evaluate all 48 candidate poses at the recorded, grid-quantized centre.
For errors strictly below 6 mm also reverse the signed error, without rounding
back to the grid. These hypothetical poses isolate direction at the same length.
All arrays used here are for evaluation only.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
from radial_audit import audit_rows, ALL

HERE = Path(__file__).resolve().parent


def calculate(folder):
    code = HERE.parent / 'code/simulator'
    if not code.is_dir():
        code = folder.parent / 'code/simulator'
    sys.path.insert(0, str(code))
    from coral.scene_3d import generate_scene
    from coral import physics_push_grasp as phys
    from coral.config import CELL, LOW, GRASPS
    assert len(GRASPS) == 48
    heading, _, height, opening = np.array(GRASPS).T
    axes = np.stack((np.cos(np.deg2rad(heading)),np.sin(np.deg2rad(heading))),axis=1)
    sides = np.stack((-axes[:,1],axes[:,0]),axis=1)
    assert np.allclose(axes[:,0]**2 + axes[:,1]**2, 1., atol=1e-15, rtol=0)
    assert len(np.unique(heading))==13 and min(opening)==.082 and max(opening)==.085
    groups = audit_rows(folder)
    with (folder/'positions.csv').open() as f:
        digests = {int(r['seed']): r['scene_sha256'] for r in csv.DictReader(f)}
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow('seed sensor capture feasible capture_bits feasible_bits'.split())
    counts = {s: np.zeros(8, dtype=int) for s in ALL}
    comparison = io.StringIO()
    original = csv.writer(comparison, lineterminator='\n')
    original.writerow('seed sensor true_count fitted_count shared new lost true_bits'.split())
    reflected = io.StringIO()
    pairs = csv.writer(reflected, lineterminator='\n')
    pairs.writerow('seed sensor original_count reversed_count original_bits reversed_bits'.split())
    subsets = {s: [] for s in ALL}
    all_pairs, unique = [], {}
    for seed, rows in sorted(groups.items()):
        scene = generate_scene('V', seed)
        buf = json.dumps(asdict(scene), sort_keys=True).encode()
        assert hashlib.sha256(buf).hexdigest() == digests[seed], seed
        true_mask = phys.feasible_corridors(scene)
        assert true_mask.any()
        body=scene.target
        assert body.kind=='cylinder' and body.bottom==0 and not body.tipped
        assert not any(item.tipped for item in scene.clutter)
        assert .028<=body.hx<=.032 and .098<=body.h<=.123
        assert np.all((height>.009) & (height<body.h-.009))
        cache, opposites = {}, {}
        for sensor in ALL:
            e, lost, dx, dy = rows[sensor]
            pos = np.asarray(scene.target.center) + np.array([dx, dy]) / 1000
            grid = np.rint((pos - LOW[:2]) * 8 / CELL).astype(int)
            centre = LOW[:2] + grid * CELL / 8
            assert np.max(np.abs(pos-centre)) < 1e-14
            key = tuple(grid)
            if key not in cache:
                capture = phys._capture(scene, *centre)
                ok = phys.feasible_corridors(scene, centre)
                assert np.all(~ok | capture)
                cache[key] = (capture, ok)
            cap, feasible = cache[key]
            # Analytical rectangle in mm, evaluated independently of the simulator predicate.
            a,b=axes@[-dx,-dy],sides@[-dx,-dy]
            r=1000*body.hx
            rectangle=(r-64<a)&(a<6)&(np.abs(b)<500*opening-r)
            assert np.array_equal(rectangle,cap), (seed,sensor)
            assert lost == (not feasible.any()), (seed, sensor)
            assert e >= 6 or cap.all()
            assert e < math.hypot(36, 14.5) or not cap.any()
            def bits(a):
                return ''.join('1' if t else '0' for t in a)
            writer.writerow([seed, sensor, int(cap.sum()), int(feasible.sum()), bits(cap), bits(feasible)])
            original.writerow([seed, sensor, int(true_mask.sum()), int(feasible.sum()),
                               int((true_mask & feasible).sum()), int((~true_mask & feasible).sum()),
                               int((true_mask & ~feasible).sum()), bits(true_mask)])
            if e < 6:
                # Keep the measured length. Do not quantise a hypothetical pose.
                mirror = 2 * body.center - centre
                assert np.allclose(1000 * (mirror - body.center), [-dx,-dy], rtol=0, atol=1e-11)
                assert math.isclose(1000*math.dist(body.center, mirror), e, rel_tol=0, abs_tol=1e-11)
                if key not in opposites:
                    assert phys._capture(scene, *mirror).all()
                    opposites[key] = phys.feasible_corridors(scene, mirror)
                reflected_mask = opposites[key]
                pairs.writerow([seed, sensor, int(feasible.sum()), int(reflected_mask.sum()),
                                bits(feasible), bits(reflected_mask)])
                pair = seed, bool(feasible.any()), bool(reflected_mask.any())
                subsets[sensor].append(pair)
                all_pairs.append(pair)
                assert unique.setdefault((seed,dx,dy), pair) == pair
            counts[sensor] += np.array([e < 6, e < 6 and lost, not cap.any(),
                                        cap.any() and lost, not lost, cap.all(),
                                        cap.all() and lost, e >= math.hypot(36, 14.5)],dtype=int)
    summary = io.StringIO()
    table = csv.writer(summary, lineterminator='\n')
    table.writerow('sensor under6 lost_under6 no_capture all_captures_collide retained all_48_capture lost_despite_48 beyond_outer'.split())
    for s, arr in counts.items():
        assert arr[2:5].sum() == len(groups)
        table.writerow([s] + arr.tolist())
    table.writerow(['All'] + sum(counts.values()).tolist())
    turns = io.StringIO()
    counts_writer = csv.writer(turns, lineterminator='\n')
    counts_writer.writerow('subset pairs kept_both kept_to_lost lost_to_kept lost_both bays changed_bays'.split())
    subsets.update({'All':all_pairs, 'Distinct':list(unique.values())})
    for sensor, outcomes in subsets.items():
        cells = [sum((x,y)==(a,b) for _,x,y in outcomes)
                 for a,b in [(True,True),(True,False),(False,True),(False,False)]]
        assert sum(cells)==len(outcomes)
        counts_writer.writerow([sensor, len(outcomes), *cells, len({s for s,_,_ in outcomes}),
                                len({s for s,x,y in outcomes if x!=y})])
    return {'geometry_by_fit.csv': stream.getvalue(), 'geometry_counts.csv': summary.getvalue(),
            'library_by_fit.csv':comparison.getvalue(), 'reflection_by_fit.csv':reflected.getvalue(), 'reflection_counts.csv':turns.getvalue()}


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE)
    parser.add_argument('--output', type=Path, help='Write summaries to this folder instead of checking the archive')
    args = parser.parse_args()
    for name, body in calculate(args.input).items():
        if args.output:
            (args.output/name).write_bytes(body.encode())
        else:
            assert (args.input/name).read_bytes() == body.encode(), name
        print('Generated' if args.output else 'Verified', name)
