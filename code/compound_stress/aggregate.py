"""COMPOUND_DIR estimator: common episode bootstrap, exact conditional signed ranks and 9-cell Holm."""
import json,hashlib,itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from matrix import ROOT,BASE,FLEET_DIR,SEEDS,ARMS,CONDITIONS,BSC,sha,manifest
from inference import signed_rank,holm

FILES=[ROOT/'rows'/f'{ep}.json' for ep in SEEDS]
COUNTS=['completed_items','arrived_bays','v_false','v_count','physical_starts','stale_executions','stale_linked_events',
        'all_collisions_instabilities','revisions_per_episode','net_updates','direct_robot_updates','cascaded_robot_updates',
        'sent','dropped','wasted_bits','dispatched_bits']
RATIOS={'retrieval_pct':('completed_items','arrived_bays',1),'v_false_pct':('v_false','v_count',1),
        'stale_start_pct':('stale_executions','physical_starts',1),'awar_pct':('wasted_bits','dispatched_bits',1),
        'direct_revision_radius_pct':('direct_robot_updates','net_updates',9),'cascaded_revision_radius_pct':('cascaded_robot_updates','net_updates',9)}
METRICS=['throughput',*COUNTS[:10],*RATIOS,'direct_max_robots','cascaded_revision_max_pct']
C={'unified_minus_baseline':[-1,0,0,1],'perc_only_minus_baseline':[-1,0,1,0],
   'unified_minus_perc_only':[0,0,-1,1],'lease_only_minus_baseline':[-1,1,0,0],'interaction':[1,-1,-1,1]}
RNG=20261203
idx=np.random.default_rng(RNG).integers(50,size=(10000,50))
weights=np.array([np.bincount(i,minlength=50) for i in idx],float)
def ci(a):
    return np.quantile(a,[.025,.975]).tolist()
def stat(a):
    return dict(mean=float(a.mean()),ci95=ci((weights@a)/50))
def pooled(rows):
    ret={}
    for metric,(num,den,mul) in RATIOS.items():
        x,y=(np.array([r[k] for r in rows]) for k in (num,den))
        assert min(y)>0
        ret[metric]=(100*x.sum()/(mul*y.sum()),100*(weights@x)/(mul*(weights@y)))
    return ret

def audit(raw):
    ref=json.loads((FLEET_DIR/'meas_m2_fleet_async.json').read_bytes())['raw']['radio']
    rename={'completed_items':'retrieved','arrived_bays':'arrived','direct_max_robots':'direct_revision_max_robots',
            'stale_linked_events':'stale_linked_collisions_instabilities'}
    checked=0
    for r in raw:
        sc=r['sc']
        hist=r['reach_histogram']
        assert all(0<=d<=3 and d<=c<=9 and w>0 for d,c,w in hist)
        assert sum(w for d,c,w in hist)==r['net_updates']
        assert sum(d*w for d,c,w in hist)==r['direct_robot_updates']
        assert sum(c*w for d,c,w in hist)==r['cascaded_robot_updates']
        assert max(d for d,c,w in hist)==r['direct_max_robots']
        assert abs(100*max(c for d,c,w in hist)/9-r['cascaded_revision_max_pct'])<1e-12
        if r['sensor']=='nominal_sync' and ARMS[r['arm']][0]=='v1':
            test=ref[sc+'@0s/0%'][ARMS[r['arm']][1]]
            for k in [*METRICS,'makespan','sent','dropped','direct_robot_updates','cascaded_robot_updates']:
                if k in ('v_false','v_count','v_false_pct'):continue
                i=r['ep']-SEEDS.start
                value=100*test['stale_executions'][0][i]/test['physical_starts'][0][i] if k=='stale_start_pct' else test[rename.get(k,k)][0][i]
                assert r[k]==value,(sc,k,r['ep'],value,r[k])
            checked+=1
    assert checked==300
    return checked

def main():
    design=json.loads((ROOT/'runtime_design.json').read_bytes())
    current=json.loads(json.dumps(manifest()))
    for f in ("fleet_async/inference.py","compound_stress/aggregate.py"):
        del current["sources"][f]
    assert design==current
    assert set(FILES)==set((ROOT/'rows').glob('*.json'))
    raw=[];scenes={}
    for ep,f in zip(SEEDS,FILES):
        shard=json.loads(f.read_bytes())
        assert all(r['ep']==ep for r in shard['episodes'])
        for k,v in shard['scene_hashes'].items():
            assert scenes.setdefault(k,v)==v
        raw+=shard['episodes']
    for k,v in scenes.items():
        path=FLEET_DIR/'scenes'/k
        assert sha(path if path.is_file() else ROOT/'scenes'/k)==v
    key={(r['sc'],r['sensor'],r['arm'],r['ep']):r for r in raw}
    assert len(raw)==len(key)==1800
    checked=audit(raw)
    families=defaultdict(list)
    cells={}
    for sc in design['fleets']:
        cells[sc]={}
        for condition in CONDITIONS:
            cell=cells[sc][condition]=dict(arms={},contrasts={},pooled_contrasts={})
            arrays=[];prs=[]
            for arm in ARMS:
                rows=[key[sc,condition,arm,ep] for ep in SEEDS]
                totals={k:int(sum(r[k] for r in rows)) for k in COUNTS}
                p=pooled(rows)
                prs.append(p)
                arr=np.array([[r[k] for k in METRICS] for r in rows],float)
                arrays.append(arr)
                cell['arms'][arm]=dict(episodes=len(rows),totals=totals,
                    direct_max_robots=max(r['direct_max_robots'] for r in rows),
                    cascaded_revision_max_pct=max(r['cascaded_revision_max_pct'] for r in rows),
                    pooled={k:dict(pct=float(a),ci95=ci(v)) for k,(a,v) in p.items()},
                    metrics={k:stat(arr[:,j]) for j,k in enumerate(METRICS)})
            for name,coef in C.items():
                delta=np.einsum('i,ijk->jk',coef,arrays)
                d=cell['contrasts'][name]={}
                for j,k in enumerate(METRICS):
                    x=delta[:,j]
                    d[k]=dict(**stat(x),**signed_rank(x))
                    families[name,k].append(d[k])
                cell['pooled_contrasts'][name]={k:dict(delta_pp=float(sum(c*p[k][0] for c,p in zip(coef,prs))),
                    ci95=ci(sum(c*p[k][1] for c,p in zip(coef,prs)))) for k in RATIOS}
    for rows in families.values():
        assert len(rows)==9
        holm(rows)
    design['analysis_sha256']={str(f.relative_to(BASE)):sha(f) for f in (ROOT/'aggregate.py',FLEET_DIR/'inference.py')}
    design['scenes']=dict(count=len(scenes),sha256=hashlib.sha256(json.dumps(scenes,sort_keys=True).encode()).hexdigest())
    design['row_sha256']={f.name:sha(f) for f in FILES}
    payload=dict(schema='CORAL2-CompoundStress-v1',design=design,arm_order=list(ARMS),contrast_coefficients=C,paired_metric_order=METRICS,
        inference=dict(bootstrap_replicates=len(idx),seed=RNG,interval='Pointwise 95% percentile, paired resampling of common test seed IDs across all arms.',
                       test='Exact two-sided signed-rank sign permutations after rounding to 12 decimals, omitting zeros, midranks for ties. Pooled ratios have paired bootstrap CIs only.',
                       family='Holm across nine fleet x condition cells separately per episode metric and contrast.',
                       units='Episode means, counts per episode, throughput in items/min, percentages and differences in pp. Maxima in metrics are means of episode maxima. Arm maxima are over individual updates.',
                       definitions='Retrieval uses actual arrivals. Pooled ratios weight by total exposures. Direct counts eligible live retargets to the source bay inside the frontier (comparable subset for Naive). Cascaded includes all attributed downstream revisions. V false = ever closed before first clear. Physical starts = clears and grasps. AWAR uses wasted / dispatched bits.'),
        audit=dict(rollouts=len(raw),cells=9,arm_cells=36,missing_cells=0,missing_episodes=0,nominal_v1_matches_m2=checked,
                   nonfinite_values=0,tests=len(families)*9,holm_families=len(families)),
        cells=cells,episodes=raw)
    path=ROOT/'meas_m3_compound_stress.json'
    path.write_text(json.dumps(payload,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
    print(payload['audit'])
    for sc,ss in cells.items():
        for sen,d in ss.items():
            print(sc,sen,*[(k,round(x['retrieval_pct']['mean'],3),round(x['retrieval_pct']['p_holm'],6)) for k,x in d['contrasts'].items()])
if __name__=='__main__':main()
