"""Consolidate fresh results only; abort on any absent or unpaired design cell."""
import sys
import platform
import os
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from importlib.metadata import version
from evaluate import *
from inference import *
from trajectories import read, TRACE, PAIR_SENSOR, selection

MAIN=OUT/'single_bay_metrology.json'
NAMES={'v1':'CORAL-v1','filter':'Filter-3×3','robust':'RobustPose+3×3',
       'corrob':'RobustPose+3×3+Corrob','full':'CORAL-2.0 Full','calibrated':'CORAL-2.0 Calibrated',
       'full_no_lr':'Full without LR threshold','no_dag':'CORAL-2.0 w/o Dep-DAG',
       'collision':'CollCheck-Stop','lateral':'Push-First','aff':'Affordance-NBV','vol':'Volumetric-IG'}
for k,a in ALPHA.items():NAMES.setdefault(k,f'Full λ={round(1/a)}')
TABLE=defaultdict(list)
PROBE=defaultdict(list)

def load():
    TABLE.clear()
    PROBE.clear()
    count=Counter()
    required={'held':28800,'raw':900,'chain':240,'cal':3780,'blind':3600}
    assert sum(len(v) for v in SPLITS.values())==len(set(sum(SPLITS.values(),[])))
    assert len(list((OUT/'rows').glob('*.json')))==840
    assert len(list((OUT/'probes').glob('*.json')))==420
    online=set()
    signatures={}
    for stage,seed,reg in jobs(list(SPLITS)):
        rows=read(OUT/'rows'/f'{stage}_{seed}_{reg or "suite"}.json')
        expected=cells(stage)
        assert len(expected)==len(set(expected))
        assert [(r['sensor'],r['method'],r['protocol']) for r in rows]==expected
        assert len({r['scene_sha256'] for r in rows})==1
        for r in rows:
            s,k,a=r['sensor'],r['method'],r['protocol']
            assert r['seed']==seed and r['stage']==stage and (reg is None or reg==r['regime'])
            assert (r['status']=='retrieved')==bool(r['success'])
            if a=='A':assert not r['clears']
            if reg and k in METRO and s in CORE:assert r['anchor_error_mm'] is not None
            sigkey=(stage,seed,'VB' if reg in ('V','B') else reg,s)
            assert signatures.setdefault(sigkey,r['frame0_sha256'])==r['frame0_sha256']
            TABLE[stage,s,k,a].append(r)
            count[stage]+=1
            recorded=(k=='full' and a=='B' and (stage=='chain' or
                      (stage=='held' and reg in ('V','B') and s==PAIR_SENSOR)))
            assert ('online_sha256' in r)==recorded
            if recorded:
                path=OUT/'online'/f"{seed}_{r['regime']}.json"
                assert path not in online and r['online_sha256']==sha(path.read_bytes()),path.name
                online.add(path)
        if stage=='held' or (stage=='cal' and reg in ('V','B')):
            probes=read(OUT/'probes'/f'{stage}_{seed}_{reg}.json')
            assert [p['sensor'] for p in probes]==list(CORE if stage=='held' else CORE[:-1])
            for p in probes:
                assert p['seed']==seed and p['regime']==reg
                if stage=='held':
                    assert set(p['data'])==set(METRO)
                    for proposal in p['data'].values():
                        assert len(proposal['per_view_xy_mm'])==13
                        assert proposal['registered']['n']==sum(q is not None for q in proposal['per_view_xy_mm'])
                else:
                    row=next(r for r in rows if r['sensor']==p['sensor'] and r['method']=='full')
                    assert p['lock']==row['lock_view']
                    before=row['pre_views'][:p['lock']]
                    assert sorted(before+[q['view'] for q in p['postlock']])==list(range(13))
                PROBE[stage,p['sensor'],reg].append(p)
    assert online==set((OUT/'online').glob('*.json')) and len(online)==260
    assert dict(count)==required
    assert len(TABLE)==sum(len(cells(s)) for s in SPLITS)
    return dict(episodes=dict(count),total=sum(count.values()),cells={k:len(cells(k)) for k in SPLITS},
                distinct_cells=len(TABLE),missing_cells=0,missing_episodes=0,nonfinite_numbers=0,
                matched_inputs=True,unique_frame_groups=len(signatures),
                complete_shards=840,diagnostic_shards=420,checked_online_records=len(online),
                all_metrology_arms_locked=True)

def extract(s,k,stage='held',reg=None,protocol='B'):
    rows=TABLE[stage,s,k,protocol]
    assert rows
    return [r for r in rows if reg is None or r['regime'] in reg]

def compare(x,y):
    out={'retrieval':paired(x,y,lambda r:r['success'])}
    for name,regs,func in [('v_false',('V',),lambda r:r['first_closed'] is not None),
                          ('b_detection',('B',),lambda r:r['first_closed'] is not None),
                          ('dv_unnecessary_clear',('D','V'),lambda r:r['clears']>0)]:
        out[name]=paired([r for r in x if r['regime'] in regs],[r for r in y if r['regime'] in regs],func)
    return out

def matched(stage,s,methods,protocol='B'):
    out={}
    for k in methods:
        rows=extract(s,k,stage,protocol=protocol)
        out[k]=basic(rows)
        out[k]['by_regime']={reg:basic([r for r in rows if r['regime']==reg]) for reg in 'DVB'}
    diffs={}
    pairs=[('full',k) for k in methods if k!='full']
    for a,b in [('filter','v1'),('robust','filter'),('corrob','robust'),('calibrated','full_no_lr')]:
        if a in methods and b in methods:pairs.append((a,b))
    for a,b in pairs:
        diffs[a+'-'+b]=compare(extract(s,a,stage,protocol=protocol),extract(s,b,stage,protocol=protocol))
    return dict(arms=out,paired=diffs)

def operating():
    result={}
    for s in ROC:
        result[s]=[]
        strict=extract(s,'full')
        for a in ALPHAS:
            k=arm_for(a)
            r=extract(s,k)
            v=[x for x in r if x['regime']=='V']
            locks=[x for x in v if x['anchor_infeasible']==False]
            nf=sum(x['first_closed'] is not None for x in locks)
            point=basic(r)
            point.update(alpha_cert=a,lr_threshold=round(1/a),method=k,
                        ville_conditional_reference=a,
                        observed_v_rate_le_alpha=point['v_false_rate']<=a,
                        uncond_cp_upper_le_alpha=point['v_false_exact_upper95']<=a,
                        retaining_v_n=len(locks),retaining_v_false=nf,
                        retaining_v_rate=ratio(nf,len(locks)),retaining_v_cp_upper95=cp_upper(nf,len(locks)),
                        paired_minus_strict=compare(r,strict))
            result[s].append(point)
    return result

def calibration(s,block=None):
    out={}
    for reg,key in [('V','clear'),('B','blocked')]:
        probes=PROBE['cal',s,reg]
        online=extract(s,'full','cal',(reg,))
        assert len(probes)==len(online)==60
        assert [p['seed'] for p in probes]==[r['seed'] for r in online]
        if block is not None:
            probes=[p for p in probes if block<=p['seed']<block+30]
            online=[r for r in online if block<=r['seed']<block+30]
            assert len(probes)==len(online)==30
        def calc(hit,trial,where=lambda t:True):
            return score([(sum(t[hit] for t in p['postlock'] if where(t)),
                           sum(t[trial] for t in p['postlock'] if where(t))) for p in probes])
        def actual(strict):
            return score([(sum(t[2] for t in r['trials'] if not strict or t[3]),
                           sum(t[1] for t in r['trials'] if not strict or t[3])) for r in online])
        extended=calc('hits','trials')
        active=calc('active_hits','active')
        selected=actual(False)
        result=dict(n_bays=len(probes),eligible_bays=sum(bool(p['eligible']) for p in probes),
                    eligible_sweeps=sum(len(p['eligible']) for p in probes),fixed_lock_all_cameras=extended,
                    by_camera={i:calc('hits','trials',lambda t:t['view']==i) for i in range(1,13)},
                    measured_policy_prefix_at_fixed_lock=calc('hits','trials',lambda t:t['online_prefix']),
                    nominated_including_after_crossing=calc('hits','nominated'),
                    fixed_lock_lr_active=active,online_lr_active=selected,strict_previous_guard_lock=actual(True))
        if reg=='V':
            p0=m.GRID[0].p0
            result.update(mu0=extended['mu'],p0_cal=extended['wilson_upper95'],frozen_p0=p0,
                    marginal_upper_le_p0=extended['wilson_upper95']<=p0,
                    scene_any_hit_upper_le_p0=extended['seed_any_hit_cp_upper95']<=p0,
                    active_probe_upper_le_p0=None if active['opportunities']==0 else active['wilson_upper95']<=p0,
                    online_null_status='no_eligible_updates' if selected['opportunities']==0 else
                    ('marginally_consistent' if selected['wilson_upper95']<=p0 else 'not_established'))
        if block is not None:result.pop('by_camera')
        out[key]=result
    return out

def distribution(rows):
    err=[r['anchor_error_mm'] for r in rows]
    assert all(e is not None for e in err)
    return dict(n=len(err),median_mm=float(np.median(err)),mean_mm=mean(err),
                rmse_mm=float(np.sqrt(np.mean(np.square(err)))),p95_mm=float(np.quantile(err,.95)))

def uncertainty(s,k):
    rows=extract(s,k)
    cal=extract(s,k,'cal')
    p_all=[q['data'][k] for reg in 'DVB' for q in PROBE['held',s,reg]]
    vb=[q['data'][k] for reg in 'VB' for q in PROBE['held',s,reg]]
    assert len(p_all)==len(rows)==300 and len(vb)==200 and len(cal)==180
    def repeatability(field):
        good=[p[field] for p in vb if p[field]['n']>=2]
        v=[g['variance_mm2'] for g in good]
        return dict(n_scenes=len(good),n_proposals=sum(g['n'] for g in good),excluded=200-len(good),
                    rms_within_scene_sd_mm=np.sqrt(mean(v)) if v else None)
    rep=repeatability('registered')
    ua=rep['rms_within_scene_sd_mm']
    depth=np.sqrt(mean([p['depth_variance_mm2'] for p in p_all]))
    delta=np.mean([r['anchor_delta_mm'] for r in cal],axis=0)
    bias=float(np.linalg.norm(delta))
    quant=m.CELL*1000/np.sqrt(12)
    ub=np.sqrt(quant**2+depth**2+bias**2)
    uc=np.hypot(ua,ub)
    def by_subset(sub):
        n=sum(r['anchor_error_mm']<=2*uc for r in sub)
        return dict(**distribution(sub),covered=int(n),coverage=n/len(sub))
    return dict(**by_subset(rows),u_A_mm=ua,u_B_mm=ub,u_c_mm=uc,U95_mm=2*uc,
            quantization_mm=quant,depth_xy_mm=depth,calibration_bias_mm=bias,
            calibration_bias_xy_mm=delta,calibration_n=len(cal),repeatability=rep,
            selected_view_repeatability=repeatability('selected'),
            by_regime={g:by_subset([r for r in rows if r['regime'] in g]) for g in ('D','V','B','VB')})

def decomposition(s):
    table={}
    for k in ARMS:
        rows=extract(s,k,reg=('V',))
        assert len(rows)==100 and all(r['anchor_infeasible'] is not None for r in rows)
        feasible=[r for r in rows if not r['anchor_infeasible']]
        nf=sum(r['first_closed'] is not None for r in feasible)
        total=sum(r['first_closed'] is not None for r in rows)
        guard=[r for r in rows if r['first_guard_lock'] is not None]
        lost_at_close=sum(r['closed_infeasible']==True for r in rows)
        nbad=len(rows)-len(feasible)
        table[k]=dict(n=100,v_anchor_infeasible=nbad,infeasible_rate=nbad/100,
                     feasible_locks=len(feasible),false_closures=total,
                     false_closures_on_infeasible=total-nf,false_closures_on_retaining_lock=nf,
                     conditional_n=len(feasible),conditional_rate=ratio(nf,len(feasible)),
                     conditional_cp_upper95=cp_upper(nf,len(feasible)),joint_rate=nf/100,
                     joint_infeasible_and_false_rate=(total-nf)/100,overall_false_rate=total/100,
                     false_with_infeasible_anchor_at_closure=lost_at_close,
                     guarded_locks=len(guard),guarded_infeasible=sum(r['guard_infeasible'] for r in guard),
                     first_anchor_errors=distribution(rows))
    x,y=extract(s,'full',reg=('V',)),extract(s,'v1',reg=('V',))
    diffs=dict(v_anchor_infeasible=paired(x,y,lambda r:r['anchor_infeasible']),
               v_false=paired(x,y,lambda r:r['first_closed'] is not None),
               false_on_infeasible=paired(x,y,lambda r:r['anchor_infeasible'] and r['first_closed'] is not None),
               false_on_retaining=paired(x,y,lambda r:not r['anchor_infeasible'] and r['first_closed'] is not None),
               v_error=median_pair(x,y),all_error=median_pair(extract(s,'full'),extract(s,'v1')))
    return dict(arms=table,full_minus_v1=diffs)

def suites(stage):
    arms=CHAIN if stage=='chain' else SUITE
    rows={k:extract('nominal',k,stage) for k in arms}
    def summarize(x):
        return dict(arms={k:{**basic(rs),**timing(rs)} for k,rs in x.items()},
            paired_full_minus={k:paired(x['full'],rs,lambda r:r['success']) for k,rs in x.items() if k!='full'})
    result=summarize(rows)
    result['paired_plan_incidence_full_minus']={k:paired(rows['full'],rs,lambda r:r['chain_plans']>0)
                     for k,rs in rows.items() if k!='full'}
    result['paired_second_incidence_full_minus']={k:paired(rows['full'],rs,lambda r:r['second_steps']>0)
                     for k,rs in rows.items() if k!='full'}
    if stage=='raw':
        def strata(field):
            return {s:summarize({k:[r for r in rs if r[field]==s] for k,rs in rows.items()})
                        for s in sorted(set(r[field] for r in rows['full']))}
        result.update(by_shape=strata('sku'),by_stratum=strata('regime'),
            shape_by_stratum={shape:{g:dict(n=len(sub),retrieved={k:sum(r['success'] for r in rs
                     if r['sku']==shape and r['regime']==g) for k,rs in rows.items()})
                    for g in sorted(set(r['regime'] for r in rows['full']))
                    for sub in [[r for r in rows['full'] if r['sku']==shape and r['regime']==g]]}
                    for shape in ('mug','carton','bottle')})
    return result

def metadata(workers):
    # Check the public package pins. The accelerator build is not used for single bays.
    torch_version,pulp_version=version('torch'),version('pulp')
    assert np.__version__=='1.26.4' and torch_version.split('+')[0]=='2.6.0' and pulp_version=='3.3.2'
    assert 1<=workers<=44
    release=OUT.parents[1]
    manifest={name:h for h,name in (line.split('  ',1) for line in (release/'SHA256SUMS').read_text().splitlines())}
    sources={}
    for p in [*m.SIMULATOR.rglob('*.py'), *OUT.glob('*.py'), OUT/'frozen_config.json',
              OUT/'frozen_config.sha256', OUT/'scene_index.json']:
        name=str(p.relative_to(release))
        assert sha(p.read_bytes())==manifest[name],name
        sources[name]=manifest[name]
    assert len(SCENE_INDEX)==210
    def digest(paths):
        return sha(pack({p.name:sha(p.read_bytes()) for p in paths}))
    return dict(host=platform.machine(),python=sys.version,platform=platform.platform(),python_executable=Path(sys.executable).name,
                torch=torch_version,numpy=np.__version__,pulp=pulp_version,
                workers=workers,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
                openblas_coretype=os.environ.get('OPENBLAS_CORETYPE'),
                suite_manifest_sha256=sha((OUT/'scene_index.json').read_bytes()),
                raw_episode_shards_sha256=digest((OUT/'rows').glob('*.json')),
                raw_metrology_shards_sha256=digest((OUT/'probes').glob('*.json')),
                raw_online_shards_sha256=digest((OUT/'online').glob('*.json')),
                code_sha256={p.name:sha(p.read_bytes()) for p in OUT.glob('*.py')},
                verified_upstream_sha256=sources,frozen_config_sha256=sha((OUT/'frozen_config.json').read_bytes()),
                thresholds=TH,p0=m.GRID[0].p0,beta=.9,alpha_default=.05,controller_params=PARAMS,
                simulation=asdict(SimConfig()),splits=SPLITS,method_names=NAMES,
                depth_noise_scale=DEPTH,pixel_flip_probability=FLIPS,patch_size=PATCH,
                protocol_matrix={k:cells(k) for k in SPLITS},bootstrap_replicates=B,bootstrap_seed=BS_SEED)

NOTES={
 'sampling':'All reported outcomes use the supplied single-bay episodes. Common seed, regime, camera and push count couple frame noise. Every seed is run across the entire assigned matrix. The 1800000 block was historical benchmark development. The 1850000 block is separate. Calibration is disjoint from held and blind. Half of it contributed to the historical alarm selection. The historical blind set is a fixed replication split.',
 'noise':'Depth standard deviation in mm is scale × (1.5 + 4 z²) for range z in metres. All scales use 3% edge dropout. Structured patches use 2 or 3 edge-centred squares (e3 draws height and width independently from 3..5), object pixels only. Persistent corruption is the fixed-world layer.persistent simulator rule. Geometry never enters decisions.',
 'methods':'V1 first registration is single-frame Phase-1 fit with subsequent refitting. Filter, Robust and Corrob all use the same 15 mm depth-consistent 3x3 majority as Full. This differs from archived unconditioned majority baselines. Corrob adds distinct-view shared obstacle support to Robust. Full uses frozen alarm gating and the staged planner. Full_no_lr is an additional matched control, changing only the threshold gate. Calibrated is the requested prespecified alpha=.10. No tuning used test outcomes.',
 'calibration':'For each first Full lock freeze the anchor. V uses physically feasible sweeps. B uses wall-valid sweeps colliding in continuous simulator physics (capture-only failures excluded). Present remaining recorded pre-clear views, then unused cameras in ascending ID, once each. This fixed-lock diagnostic cannot change the policy. X is 1 for a sweep with a cell having >=2 current obstacle returns and prior support in another view, else 0. Include all post-lock frames in the monitored score including zeros without prior nomination. Active LR separately requires prior nomination and no previous threshold crossing. Online LR counts come only from actual guarded updates at the contemporaneous anchor. strict_previous_guard_lock excludes same-frame guard starts.',
 'calibration_limits':'p0_cal is one-sided 95% Wilson for the marginal monitored score. Repeated sweeps and views are dependent. Seed bootstrap resamples 60 paired triplets. A zero-event bootstrap is degenerate. Seed any-hit CP is a separate scene-level estimand. No eligible trials means undefined, never a zero rate. Neither the diagnostic nor an observed false-closure rate proves the per-history conditional null.',
 'operating':'B detection and V false closure use first closure before clearing. Mean unnecessary clears is the sum of all D/V pushes divided by all bays. A second mean uses D/V bays only. The Ville reference applies only to a retained fixed registration with a valid conditional null. Unconditional V outcomes also include the unguarded path. Reuse identical Full and Calibrated rows across tables.',
 'uncertainty':'The measurand is the horizontal target centre in shelf coordinates. The reported radial error is the Euclidean distance from the first registered centre before clearing to the reference centre, in mm. For each static V/B scene, compute separate one-frame proposals in shelf coordinates at all 13 cameras with the fitting branch at the first lock. For Type A, sum the two within-scene sample variances and take the square root of their mean across scenes with at least two proposals. Repeat this calculation for the policy-selected subset of cameras. Frozen estimates are never copied across views. Each depth term propagates axial standard uncertainty via ray XY norm, RMS across accepted target-label returns through registration then across 300 scenes, without assuming independent pixels. Type B = RSS of 15/sqrt(12) voxel allowance, depth and norm of mean signed XY error on 180 separate calibration bays for the same sensor and method. The persistent diagnostic uses an extra calibration condition exclusively for the bias estimate. The final registration grid itself is 1.875 mm. Bias is an uncorrected allowance. Treat components as uncorrelated for this scenario budget. Overlap of repeatability and depth is possible. Combine u_A and u_B in quadrature and set the scenario diagnostic radius R (legacy field U95) to 2u_c. Count radial errors at most U95. Empirical coverage can differ from 95%. This simulation provides no instrument traceability.',
 'risk':'Use first pre-clear lock throughout for comparability, including v1 and the unguarded Full branch which can refit. Record separately whether the pose at actual closure was infeasible. Infeasible means no physically feasible registered corridor. Joint means retaining and falsely closed per 100 V. Conditional denominator is feasible locks. Where it is zero the conditional probability is undefined. Do not infer a theorem for a moving anchor.',
 'inference':'Percentile CIs (20,000 replicates, seed 97041) resample common seed blocks retaining D/V/B triplets or within SKU for natural bays. Exact two-sided McNemar uses discordant bay pairs. The bootstrap accounts for triplet dependence. The bay-level test assumes independence between pairs. Intervals are pointwise and unadjusted. Median difference is the difference of marginal medians under paired resampling. The median of paired deltas is separate. CP limits are one-sided 95%. Rates are fractions unless named pp.',
 'timing':'Measured wall-clock ms from perf_counter_ns under parallel load. Dep search is the incremental second stage only, per invoked search. Full planner times cover each plan() call including object fitting and single-stroke search. policy_act is provided for all controllers. Empty timing distributions are inapplicable. unsolved<=2 denotes no solution in the depth-two action library. Other actions might succeed.',
 'reproduce':'For the supported simulation checks see supplementary/RUNTIME.md. Wall times and hashes including wall times will vary.'}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,required=True,help='Worker count used to generate the episode shards')
    args=parser.parse_args()
    meta=metadata(args.workers)
    audit=load()
    print('audit',audit,flush=True)
    trace=read(TRACE)
    chosen,policy=selection()
    assert trace['selection']==policy and trace['controller_sha256']==meta['code_sha256']['meas_perception.py']
    assert {k:v['recorded_online_sha256'] for k,v in trace['trajectories'].items()}=={
        k:r['online_sha256'] for k,r in chosen.items()}
    output=dict(schema='CORAL2-SingleBay-v1',audit=audit,metadata=meta,definitions=NOTES,
        trajectories=dict(file=TRACE.name,sha256=sha(TRACE.read_bytes()),selection=trace['selection'],
             verification=read(OUT/'logs'/'trace_validation.json'),
             recorded_sha256={k:v['recorded_online_sha256'] for k,v in trace['trajectories'].items()}))
    assert output['trajectories']['verification']=={
        mode:output['trajectories']['sha256'] for mode in ('record','replay1','replay2')}
    output['calibration']={s:calibration(s) for s in CORE[:-1]}
    output['calibration_by_block']={str(first):{s:calibration(s,first) for s in CORE[:-1]} for first in (1800000,1850000)}
    output['operating_curve']=operating()
    output['uncertainty']={s:{k:uncertainty(s,k) for k in METRO} for s in CORE}
    print('metrology done',flush=True)
    output['risk_decomposition']={s:decomposition(s) for s in CORE}
    output['protocol_A']=matched('held','nominal',PARITY,'A')
    output['protocol_B']={s:matched('held',s,ARMS if s in CORE else KEY) for s in ALL}
    output['sweeps']={'depth':list(DEPTH),'flip':list(FLIPS),'patch':list(PATCH),
                      'persistent':[PERSIST],'keys_in_protocol_B':list(KEY)}
    output['blind']={s:matched('blind',s,KEY) for s in BLIND}
    output['unfiltered']=suites('raw')
    output['chained']=suites('chain')
    # Portable event-level audit table, sorted by seed. Bulky wall-clock and
    # raw per-view measurements are retained in their hashed server shards.
    keys=['seed','regime','sku','status','views','clears','first_closed','lock_view',
          'anchor_error_mm','anchor_infeasible','chain_plans','second_steps']
    output['episode_index']=dict(columns=keys,rows_by_stage_sensor_method_protocol={
            '/'.join(key):[[r[c] for c in keys] for r in order(rows)] for key,rows in TABLE.items()})
    save(MAIN,output)
    print(MAIN.name,len(MAIN.read_bytes()),sha(MAIN.read_bytes()),flush=True)

if __name__=='__main__':main()
