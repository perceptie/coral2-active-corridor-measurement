"""Check the manuscript's worked examples and generated tabulations without a new policy run.

Run from a release checkout with Python 3.11 or 3.12 and NumPy 1.26.4.
Use --include-geometry to check all first-fit and reflected poses before the examples.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

SUPP = Path(__file__).resolve().parent
ROOT = SUPP.parent


def audit_views():
    data = json.loads((ROOT / "data/exact_trajectories.json").read_bytes())
    choices, tr = data["selection"], data["trajectories"]
    v, b, c = [tr[tag]["steps"] for tag in ("V", "B-1", "B-2")]
    assert len(choices["pair_eligible_seeds"]) == 36
    assert tr["V"]["seed"] == tr["B-1"]["seed"] == min(choices["pair_eligible_seeds"])
    assert tr["B-2"]["seed"] == min(choices["chain_eligible_seeds"])
    for key in ("camera", "depth_m", "corrupted"):
        assert v[0]["frame"][key] == b[0]["frame"][key]
    assert v[3]["anchor_xy_m"] == b[3]["anchor_xy_m"] == b[4]["anchor_xy_m"]
    for step in (v[3], b[3]):
        tgt = step["scene_before"]["target"]
        error = math.dist(step["anchor_xy_m"], [tgt["x"], tgt["y"]])
        assert round(error * 1000, 2) == 2.02
    assert v[3]["action"]["corridor"] == b[9]["action"]["corridor"] == 3
    assert 3 in b[3]["frame"]["blocked"] and b[3]["frame"]["ambiguous"] == [43, 45]
    assert len(b[4]["frame"]["blocked"]) == 44 and b[4]["action"]["action"] == "clear"
    assert b[4]["illustrative_blocked_sweep"]["approach_clutter"] == ["clutter_1"]
    low = np.array([0., -.18, 0.])
    cell = (8, 10, 4)
    counts = []
    for step in b[:5]:
        frame = step["frame"]
        camera = frame["camera"]
        cls = np.array(frame["filtered"])
        z = np.array(frame["depth_m"])
        rt, up, fw = np.array(camera["right_up_forward"])
        n = 0
        for i,j in zip(*np.where(cls == 2)):
            direction = fw + ((j+.5-32)*rt + (23.5-i)*up)/camera["focal_px"]
            p = camera["origin"] + z[i,j]*direction
            n += tuple(np.floor((p-low)/.015).astype(int)) == cell
        counts.append(n)
    assert counts == [0, 0, 2, 4, 4]
    # Replay the stored observations alone. The yellow cell in the drawing
    # is already occupied at view 4 and contributes no unknown-cell gain.
    sys.path.insert(0, str(ROOT/"code/perception_clearing"))
    import meas_perception
    from coral.config import SimConfig, SHAPE
    from coral.raycast_sensor import camera
    belief = meas_perception.build_belief(SimConfig(**data["config"]))
    wid = np.ravel_multi_index(cell, SHAPE)
    for t, step in enumerate(b[:5],1):
        frame = step["frame"]
        z = np.array(frame["depth_m"],dtype=np.float32)
        z[z==0] = np.inf
        belief.update(z, np.array(frame["corrupted"],dtype=np.uint8),camera(frame["camera"]["view"]))
        ev = belief.evaluation()
        assert np.flatnonzero(ev.amb).tolist()==frame["ambiguous"]
        assert np.allclose(belief.guard_log,frame["guard_log"],atol=1e-12,rtol=0)
        if t==4:
            assert belief.confirmed[wid] and not belief.unknown[wid]
            assert all(wid in belief._rows[k] for k in (43,45)) and wid not in belief._rows[3]
            assert round(float(belief.log_odds[wid]),3)==2.2
            scores=belief.view_gains()
            assert np.flatnonzero(scores[:,0]==max(scores[:,0])).tolist()==[6,10]
            assert scores[6,1] < scores[10,1] and step["action"]["view"]==10
            print("[PASS] At view 4, cameras 6 and 10 tie. Coverage and volume gains:",
                  scores[[6,10],:2].tolist())
    hit = math.log(.9 / data["p0"])
    miss = math.log(.1 / (1 - data["p0"]))
    for k in (43, 45):
        series = [s["frame"]["guard_log"][k] for s in b[:5]]
        assert np.allclose(series, [0., 0., miss, miss+hit, miss+2*hit], rtol=0, atol=2e-14)
        assert series[3] < -math.log(data["alpha_cert"]) < series[4]
    for i, k, mm in [(1,1,75.6), (3,0,74.9)]:
        old,new = [c[i][t]["clutter"][k] for t in ("scene_before", "scene_after")]
        assert round(1000*math.hypot(new["x"]-old["x"], new["y"]-old["y"]),1) == mm
    assert c[1]["scene_before"]["clutter"][0] == c[1]["scene_after"]["clutter"][0]
    shift = math.dist(c[3]["pending_before"][0], c[3]["action"]["position"][:2])
    assert round(1000*shift,2) == 2.03
    assert [len(c[i]["frame"]["ambiguous"]) for i in (3,5)] == [32,32]
    assert c[7]["action"]["corridor"] == 15
    print("[PASS] Equal first frames, five voxel counts and sequential evidence, two push displacements and reassociation")


def audit_geometry():
    import geometry_audit
    import radial_audit
    for generate in (radial_audit.calculate, geometry_audit.calculate):
        for name, content in generate(SUPP).items():
            assert (SUPP/name).read_bytes() == content.encode(), name
            print("[PASS]", name)
    rank=json.loads((SUPP/"radial_counts.json").read_bytes())
    for name,n,bays,swaps in [("all",1400,96,10),("depth",500,60,7),
                             ("under_6",998,38,7),("under_6_distinct",369,38,7)]:
        assert [rank[name][k] for k in ("rows","mixed","inversions")]==[n,bays,swaps]
    assert [rank["all"][k] for k in ("common_errors","local_errors")]==[169,11]
    def tabulate(filename):
        with (SUPP/filename).open() as stream:
            return list(csv.DictReader(stream))
    entries = tabulate("library_by_fit.csv")
    keeps = [r for r in entries if int(r["fitted_count"])>0]
    assert len(entries)==1400 and len(keeps)==862
    unusual, = [r for r in keeps if not int(r["shared"])]
    assert (unusual["seed"], unusual["sensor"]) == ("1900084","0.5x_depth")
    assert [i for i,t in enumerate(unusual["true_bits"]) if t=="1"]==[2,3,4,5]
    r, = [r for r in tabulate("geometry_by_fit.csv")
          if r["seed"]==unusual["seed"] and r["sensor"]==unusual["sensor"]]
    assert [i for i,t in enumerate(r["feasible_bits"]) if t=="1"]==[6,8]
    pos = {(r["seed"],r["sensor"]):r for r in tabulate("positions.csv")}
    mirror = tabulate("reflection_by_fit.csv")
    selected = {(r["seed"],r["sensor"]) for r in mirror}
    assert len(mirror)==len(selected)==998
    assert selected=={k for k,r in pos.items() if math.hypot(float(r["dx_mm"]),float(r["dy_mm"]))<6}
    distinct,discordant={},set()
    for r in mirror:
        rec=pos[r["seed"],r["sensor"]]
        a,b=(r[k+"_bits"].count("1") for k in ("original","reversed"))
        assert (a,b)==(int(r["original_count"]),int(r["reversed_count"]))
        assert bool(a)==(rec["anchor_infeasible"]=="0")
        key=r["seed"],rec["dx_mm"],rec["dy_mm"]
        assert distinct.setdefault(key,(a,b))==(a,b)
        if bool(a)!=bool(b):
            discordant.add(r["seed"])
    assert len(distinct)==369 and len(discordant)==44
    counts={r["subset"]:r for r in tabulate("reflection_counts.csv")}
    for subset,expected in [("All",[805,36,155,2,44]),("Distinct",[273,13,81,2,44])]:
        assert [int(counts[subset][k]) for k in ("kept_both","kept_to_lost","lost_to_kept",
                                                  "lost_both","changed_bays")]==expected
    print("[PASS] Signed and radial first-fit comparisons, library overlap and equal-length reflections")


def audit_cohort():
    from collections import Counter
    from coral.scene_3d import generate_scene
    from coral.physics_push_grasp import feasible_corridors, unlocking_push
    from coral.corridor_belief import CorridorBelief, _geometry
    from coral.config import SimConfig, LOW, CELL, SHAPE
    from coral.raycast_sensor import render
    from belief import inside_sweeps
    config = SimConfig(noise_scale=0.)
    reference = Counter()
    for seed in range(1900000,1900100):
        v, b = (generate_scene(k,seed) for k in ("V","B"))
        assert not feasible_corridors(b).any() and len(unlocking_push(b))==1
        seen = CorridorBelief(config)
        seen.update(*render(v,0,config))
        for camera_id in (5,6):
            probe=seen.fork()
            probe.update(*render(v,camera_id,config))
            if (probe.evaluation().cert & feasible_corridors(v,probe.center)).any():
                reference[camera_id]+=1
                break
        else:
            raise AssertionError(seed)
    assert sum(reference.values())==100
    print("[PASS] 100 selected V/B pairs. One extra noiseless view suffices in V and one reference push in B.")
    with (SUPP/"positions.csv").open() as stream:
        fits=list(csv.DictReader(stream))
    def find(seed,sensor):
        row,=[r for r in fits if int(r["seed"])==seed and r["sensor"]==sensor]
        return row
    r=find(1900003,"0.5x_depth")
    x=generate_scene('V',1900003).target.center+np.array([float(r["dx_mm"]),float(r["dy_mm"])])/1000
    grid=np.rint((x-LOW[:2])*8/CELL).astype(int)
    rows,*_,walls=_geometry(*grid)
    pt=np.array([15,15,2])
    assert np.allclose(x,[.20625,.00375],atol=1e-14,rtol=0)
    assert walls[2] and inside_sweeps((LOW+(pt+.5)*CELL)[None,:],x)[2,0]
    assert np.ravel_multi_index(pt,SHAPE) not in rows[2]
    assert [find(1900083,s)["lock_view"] for s in ("nominal","pixel_flip_5pct")]==["1","2"]
    from radial_audit import DEPTH
    depth = [r for r in fits if r["sensor"] in DEPTH]
    assert len(depth)==500 and all(r["lock_view"]=="1" and r["first_guarded"]=="0" for r in depth)
    print("[PASS] Sampled-template omission and observation numbers of ordinary first estimates")
    raw=json.loads((ROOT/"data/single_bay_metrology.json").read_bytes())["episode_index"]["rows_by_stage_sensor_method_protocol"]
    robust=[r[7] for r in raw["held/3x_depth/robust/B"] if r[1]=="V"]
    assert Counter(robust)=={2:89,3:10,4:1}
    for s,n in zip(("pixel_flip_5pct","pixel_flip_10pct","structured_patch_e3","structured_patch_5x5"),(14,14,8,6)):
        active=[r for r in fits if r["sensor"]==s and int(r["clears"])]
        assert len(active)==n and all(r['clear_reasons'].split('|')[0]=='search_budget'
                                     and r['status']!='retrieved' and not r['first_closed'] for r in active)
    full,short = [{r[0]: r for r in raw["raw/nominal/"+k+"/B"]} for k in ("full","no_dag")]
    assert len(full)==150 and full.keys()==short.keys()
    affected={s for s,r in full.items() if r[11]>0}
    changed={s for s in full if (full[s][3]=="retrieved")!=(short[s][3]=="retrieved")}
    assert len(affected)==15 and len(changed)==8 and changed<=affected
    print("[PASS] First fit timing, budget pushes and discordant retrievals in unfiltered bays")


def audit_scale():
    study = json.loads((ROOT/'data/fleet_async_scaling.json').read_bytes())
    groups = [('main','SA-Het/Balanced/batch'),('scale','9x18')]
    for policy,weights in [('PipeMatch',[0]), ('CORAL-v1',[101,202,303,404,505])]:
        for group, cell in groups:
            assert study['results'][group][cell]['methods'][policy]['train_seeds'] == weights
        for metric in ('retrieved','throughput','decisions'):
            a,b = (np.asarray(study['raw'][group][cell][policy][metric]) for group,cell in groups)
            assert a.shape == (len(weights),50) and np.array_equal(a,b), (policy,metric)
    print('[PASS] Matched 50 PipeMatch and 250 CORAL-v1 outcomes in the main and 9x18 scale panels')
    raw = study['raw']
    a = raw['scale']['9x18']['Strict']
    b = raw['radio']['SA-Het/Balanced/batch@3s/15%']['Strict']
    for metric in ('retrieved', 'arrived', 'throughput', 'decisions', 'revisions_per_episode',
                   'physical_starts', 'stale_executions'):
        x, y = np.asarray(a[metric]), np.asarray(b[metric])
        assert x.shape == (1,50) and np.array_equal(x,y), metric
    print('[PASS] Matched 50 Strict outcomes across the 9x18 scale and 3 s, 15% loss SA radio studies')


def audit_tables():
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, CORAL_BUILD=tmp, CORAL_DATA=str(ROOT/"data"), CORAL_AUDIT=str(SUPP))
        subprocess.run([sys.executable, "-B", str(ROOT/"figures/scripts/tables.py")],
                       cwd=ROOT, check=True, env=env)
        output = Path(tmp)
        checked = []
        for path in sorted(output.iterdir()):
            if path.suffix not in (".csv", ".tex"):
                raise AssertionError(path.name)
            if path.suffix == ".csv" or (SUPP/path.name).exists():
                assert (SUPP/path.name).read_bytes() == path.read_bytes(), path.name
                checked.append(path.name)
        transferred = {"radio.tex", "matrix.tex"}
        assert transferred <= set(checked)
        assert len(set(checked) - transferred) == 17, checked
        assert set(checked) == {
            "alternatives.tex", "blind.tex", "cal.tex", "classes.csv", "exposure1.tex",
            "exposure2.tex", "exposure3.tex", "followup.csv", "geometry.tex", "matrix.tex",
            "noclear.tex", "operating.tex", "ordering.tex", "paths.csv", "radio.tex",
            "registration.csv", "retention.tex", "scale.tex", "scan.tex",
        }
        assert len(list(output.glob("*.tex"))) == 20
        with (output / "followup.csv").open() as stream:
            rows = {r["sensor"]: r for r in csv.DictReader(stream)}
        assert len(rows) == 14
        r = rows["3x_depth"]
        assert [int(r[k]) for k in ("capture_failure","capture_failure_retrieved","collision",
                "collision_retrieved","kept","kept_retrieved")] == [36,24,47,37,17,15]
        assert int(r["capture_failure_without_push"]) + int(r["collision_without_push"]) == 60
        with (SUPP/"geometry_by_fit.csv").open() as stream:
            records = list(csv.DictReader(stream))
        key = lambda r: (int(r["seed"]),r["sensor"])
        masks = {key(r): r for r in records}
        assert len(records) == len(masks) == 1400
        a,b = [masks[1900083, s] for s in ("nominal", "pixel_flip_5pct")]
        assert a["capture"] == b["capture"] == "48" and int(a["feasible"]) == 0
        assert [i for i,bit in enumerate(b["feasible_bits"]) if bit=="1"] == [43,45]
        with (SUPP/"positions.csv").open() as stream:
            short = [r for r in csv.DictReader(stream) if math.hypot(float(r["dx_mm"]),float(r["dy_mm"]))<6]
        lost = [r for r in short if masks[key(r)]["feasible"] == "0"]
        assert [len(short), len(lost), len({r["seed"] for r in lost})] == [998,157,42]
        print("[PASS] 15 supplement row files and 4 CSVs regenerated. Verified the examples and first-fit partitions.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-geometry",action="store_true",
                        help="Recompute geometry and ordering before checking the examples")
    if parser.parse_args().include_geometry:
        audit_geometry()
    audit_views()
    audit_tables()
    audit_scale()
    audit_cohort()
