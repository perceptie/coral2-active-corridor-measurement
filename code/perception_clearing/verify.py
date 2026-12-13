"""Check synchronized deliverable semantics independently of the table generator."""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
import meas_perception as m
from coral.config import SimConfig

root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reject(t):raise ValueError(t)
def load(name):return json.loads((root/name).read_bytes(),parse_constant=reject)
def finite(x):
    if isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
    elif isinstance(x,float):assert math.isfinite(x)
def equal(a,b):assert math.isclose(a,b,rel_tol=2e-13,abs_tol=2e-13),(a,b)
x=load('meas_m1_metrology_perc.json')
t=load('m1_exact_trajectories.json')
finite(x)
finite(t)
md=(root/'meas_m1_metrology_perc_summary.md').read_text()
assert 'NaN' not in md and 'Infinity' not in md
meta=x['metadata']
assert meta['bootstrap_replicates']==20000 and meta['workers']==42
for name,h in meta['code_sha256'].items():assert digest(root/name)==h,name
assert meta['code_sha256']['meas_perception.py']==t['controller_sha256']
assert meta['p0']==m.GRID[0].p0 and m.build_belief(SimConfig()).alpha_cert==.05
assert m.build_policy('A').protocol=='A' and m.build_policy('B').protocol=='B'
active=m.build_belief(SimConfig(),alpha_cert=.2)
assert active.alpha_cert==.2 and m.build_belief(SimConfig()).alpha_cert==.05
assert all(callable(getattr(active,k)) for k in ('update','evaluation','blocker_attribution','plan','invalidate_push'))
raw=x['episode_index']['rows_by_stage_sensor_method_protocol']
assert len(raw)==151 and sum(map(len,raw.values()))==37320
assert len(x['protocol_A']['arms'])==3 and len(x['protocol_B'])==14
assert len(x['blind'])==6 and all(len(a['arms'])==4 for a in x['blind'].values())
assert len(x['risk_decomposition'])==7 and len(x['uncertainty'])==7
assert len(x['operating_curve'])==4 and len(x['calibration'])==6
assert [len(x['sweeps'][s]) for s in ('depth','flip','patch','persistent')]==[5,5,4,1]
for key,rs in raw.items():
    stage,s,k,p=key.split('/')
    assert len(set((r[0],r[1]) for r in rs))==len(rs)
    assert sorted(set(r[0] for r in rs))==meta['splits'][stage]
    assert len(rs)==dict(held=300,cal=180,blind=150,raw=150,chain=60)[stage]
    if stage in ('cal','blind','held'):assert all(sum(r[1]==reg for r in rs)==len(rs)//3 for reg in 'DVB')
    if stage=='cal':continue
    if stage=='held' and p=='A':z=x['protocol_A']['arms'][k]
    elif stage=='held' and k.startswith('full_lr'):
        z=next(a for a in x['operating_curve'][s] if a['method']==k)
    elif stage=='held':z=x['protocol_B'][s]['arms'][k]
    elif stage=='blind':z=x['blind'][s]['arms'][k]
    else:z=x['unfiltered' if stage=='raw' else 'chained']['arms'][k]
    assert z['n']==len(rs) and z['retrieved']==sum(r[3]=='retrieved' for r in rs)
    equal(sum(r[4] for r in rs)/len(rs),z['mean_views'])
    if stage in ('held','blind'):
        assert z['v_false']==sum(r[1]=='V' and r[6]!=None for r in rs)
        assert z['b_detected']==sum(r[1]=='B' and r[6]!=None for r in rs)
        equal(sum(r[5] for r in rs if r[1]!='B')/len(rs),z['mean_unnecessary_clears'])
        if p=='A':assert not any(r[5] for r in rs)
    else:
        assert sum(r[10] for r in rs)==z['plans_2step'] and sum(r[11] for r in rs)==z['verified_second_strokes']
for s,table in x['operating_curve'].items():
    assert [r['lr_threshold'] for r in table]==[200,100,50,20,10,5]
    for r in table:
        equal(1/r['alpha_cert'],r['lr_threshold'])
        if r['v_false']==0:equal(r['v_false_exact_upper95'],1-.05**(1/100))
        for k in ('full','calibrated'):
            if r['method']==k:
                b=x['protocol_B'][s]['arms'][k]
                assert all(r[f]==b[f] for f in ('retrieved','v_false','b_detected','mean_views','mean_unnecessary_clears'))
for s,regimes in x['calibration'].items():
    for kind,v in regimes.items():
        blocks=[b[s][kind] for b in x['calibration_by_block'].values()]
        assert v['n_bays']==60 and sum(b['n_bays'] for b in blocks)==60
        for mode in ('fixed_lock_all_cameras','fixed_lock_lr_active','online_lr_active'):
            for field in ('opportunities','hits','zeros'):
                assert sum(b[mode][field] for b in blocks)==v[mode][field]
                if mode=='fixed_lock_all_cameras':assert sum(a[field] for a in v['by_camera'].values())==v[mode][field]
            z=v[mode]
            if z['opportunities']:equal(z['mu'],z['hits']/z['opportunities'])
            else:assert z['mu'] is None and z['wilson_upper95'] is None
for s,arms in x['uncertainty'].items():
    assert len(arms)==3 and len(x['protocol_B'][s]['arms'])==7
    for k,u in arms.items():
        rs=raw[f'held/{s}/{k}/B']
        err=np.asarray([r[8] for r in rs])
        equal(u['median_mm'],np.median(err))
        equal(u['rmse_mm'],np.sqrt(np.mean(err**2)))
        equal(u['mean_mm'],np.mean(err))
        equal(u['p95_mm'],np.percentile(err,95))
        equal(u['u_B_mm'],math.hypot(15/math.sqrt(12),u['depth_xy_mm'],u['calibration_bias_mm']))
        equal(u['U95_mm'],2*math.hypot(u['u_A_mm'],u['u_B_mm']))
        assert u['covered']==int((err<=u['U95_mm']).sum())
        equal(u['coverage'],u['covered']/300)
        assert u['repeatability']['n_scenes']==200
    for k,y in x['risk_decomposition'][s]['arms'].items():
        rs=[r for r in raw[f'held/{s}/{k}/B'] if r[1]=='V']
        assert y['v_anchor_infeasible']==sum(r[9] for r in rs)
        assert y['v_anchor_infeasible']+y['feasible_locks']==100
        assert y['false_closures_on_infeasible']==sum(r[9] and r[6]!=None for r in rs)
        n=sum(not r[9] and r[6]!=None for r in rs)
        assert y['false_closures_on_retaining_lock']==n
        equal(y['joint_rate'],n/100)
        if y['feasible_locks']:equal(y['conditional_rate'],n/y['feasible_locks'])
        else:assert y['conditional_rate'] is None
assert sum(z['arms']['full']['n'] for z in x['unfiltered']['by_stratum'].values())==150
assert len(x['unfiltered']['arms'])==6 and len(x['chained']['arms'])==4
for group in ['unfiltered','chained']:
    for k,z in x[group]['paired_full_minus'].items():
        equal(z['delta_pp'],100*(x[group]['arms']['full']['retrieved']-x[group]['arms'][k]['retrieved'])/z['n'])
        d=z['wins']+z['losses']
        prob=math.fsum(math.comb(d,j)*.5**d for j in range(min(z['wins'],z['losses'])+1))
        equal(z['exact_mcnemar_p'],min(1.,2*prob))
tr=x['trajectories']
assert tr['sha256']==digest(root/tr['file']) and tr['sha256'] in md
assert set(tr['verification'])=={'record','replay1','replay2'} and set(tr['verification'].values())=={tr['sha256']}
for name,record in t['trajectories'].items():
    assert record['final_status']=='retrieved'
    frames=[e['frame'] for e in record['steps'] if e['frame']]
    assert len(frames)==record['views']
    for v in frames:
        for key in ('raw','corrupted','filtered','depth_m'):
            assert np.asarray(v[key]).shape==(48,64)
        assert all(v['camera'][f] is not None for f in ('pos','lookat','fov'))
    assert tr['recorded_sha256'][name]==digest(root/'online'/f"{record['seed']}_{record['regime']}.json")
    assert record['steps'][-1]['commanded_grasp_sweep']['feasible']
    assert sum(e['info'].get('contact',False) for e in record['steps'])==record['clears']
print('PASS: 151 complete cells, 37,320 episodes, 21 budgets, 49 risk partitions, 24 operating points, 24 blind cells, 3 matched trace SHA-256 values, 0 nonfinite numbers.')
