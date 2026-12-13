"""Independent serialized-file checks, including a second exact signed-rank implementation."""
from pathlib import Path
import json,hashlib,math
from collections import Counter,defaultdict
import numpy as np
BASE=Path(__file__).resolve().parent
J=BASE/'meas_m2_fleet_async.json'
M=BASE/'meas_m2_fleet_async_summary.md'
def finite(obj):
    if isinstance(obj,dict):
        for v in obj.values():finite(v)
    elif isinstance(obj,list):
        for v in obj:finite(v)
    elif isinstance(obj,float):assert math.isfinite(obj)
    else:assert obj is not None
def exact(d):
    a=[round(float(x),12) for x in d if round(float(x),12)]
    if not a:return 1.
    vals=sorted(map(abs,a))
    # Coefficients via Python integer polynomial packing (base > 2^50).
    ranks=[vals.index(abs(y))*2+vals.count(abs(y))+1 for y in a]
    shift=56
    packed=1
    for q in ranks:packed+=packed<<(q*shift)
    plus=sum(q for q,v in zip(ranks,a) if v>0)
    cutoff=min(plus,sum(ranks)-plus)
    cnt=sum((packed>>(q*shift))&((1<<shift)-1) for q in range(cutoff+1))
    return min(1.,2*cnt/(1<<len(a)))
def check():
    d=json.loads(J.read_text());md=M.read_text()
    finite(d);assert hashlib.sha256(J.read_bytes()).hexdigest() in md
    assert 'NaN' not in md and 'Infinity' not in md and md.count('## ' )>=8
    r=d['results'];raw=d['raw']
    assert {s:len(u) for s,u in raw.items()}==dict(main=16,blind=4,large=4,stop=8,scale=5,radio=15)
    family=defaultdict(list)
    combos=episodes=0
    for section,scenarios in raw.items():
        for sc,x in scenarios.items():
            assert set(x)==set(d['design']['scenarios'][section][sc])
            for name,values in x.items():
                combos+=1
                nweights=5 if name=='CORAL-v1' else 3 if name.startswith('HybMatch') or name=='HeteroMRTA-RL' else 1
                episodes+=50*nweights
                method=r[section][sc]['methods'][name]
                assert method['episodes']==50*nweights
                for k,arr in values.items():
                    m=np.asarray(arr)
                    assert m.shape==(nweights,50)
                    assert np.isclose(m.mean(),method['mean'][k],rtol=1e-12,atol=1e-10)
                completed=np.asarray(values['retrieved'])
                assert np.allclose(60*completed/values['makespan'],values['throughput'],atol=1e-9,rtol=0)
                assert np.allclose(100*completed/values['arrived'],values['retrieval_pct'],atol=1e-9,rtol=0)
                calls=np.array(values['decisions'])
                assert calls.sum()==method['host_latency']['decisions']
                assert np.isclose(np.average(values['latency_mean_ms'],weights=calls),method['host_latency']['mean_ms'],rtol=1e-10)
                if section=='radio' or name=='Strict':
                    q=method['pooled']
                    n=9 if section=='radio' else int(sc.split('x')[0])
                    for f in ['physical_starts','stale_executions','stale_linked_collisions_instabilities','all_collisions_instabilities','net_updates']:
                        assert q[f]==np.sum(values[f])
                    for kind in ['direct','cascaded']:
                        rate=100*np.sum(values[kind+'_robot_updates'])/(n*q['net_updates'])
                        assert abs(rate-q[kind+'_revision_radius_pct'])<1e-9
                    assert max(values['direct_revision_max_robots'][0])==q['direct_revision_max_robots']<=3
                    assert max(values['cascaded_revision_max_pct'][0])==q['cascaded_revision_max_pct']
                    if name in ['Loose','Balanced','Strict']:assert q['stale_executions']==q['stale_linked_collisions_instabilities']==0
                if name=='PreciseHedge':
                    hit=method['hit_rate']
                    assert section=='large' and hit['correct']==sum(values['hedge_hit'][0]) and hit['departures']==sum(values['hedge_depart'][0])
                    assert math.isclose(hit['estimate'],100*hit['correct']/hit['departures'])
            for pair,measures in r[section][sc]['contrasts'].items():
                a,b=pair.split(' minus ')
                for k,z in measures.items():
                    diff=np.mean(x[a][k],0)-np.mean(x[b][k],0)
                    assert math.isclose(z['delta'],diff.mean(),abs_tol=1e-10)
                    assert 0<=z['p_exact']<=z['p_holm']<=1
                    assert z['paired_ci95'][0]<=z['paired_ci95'][1]
                    if k=='throughput' or section=='large' and k=='awar_pct':
                        assert exact(np.round(diff,12))==z['p_exact'],(section,sc,pair,k)
                    if len(x[a][k])>1 or len(x[b][k])>1:assert len(z['crossed_ci95'])==2
                    family[section,pair,k].append(z)
    for members in family.values():
        h=0
        for rank,z in enumerate(sorted(members,key=lambda z:z['p_exact'])):
            h=max(h,(len(members)-rank)*z['p_exact'])
            assert min(1,h)==z['p_holm'] and z['family_n']==len(members)
    assert combos==232 and episodes==19900
    assert len(d['scale_endpoint'])==5
    for meth,x in d['scale_endpoint'].items():
        a,b=[np.mean(raw['scale'][n][meth]['throughput']) for n in ('6x12','36x96')]
        assert abs(b/a-x['throughput_ratio']['estimate'])<1e-12
    pooled=d['lease_matrix_counts']
    for name,q in pooled.items():
        methods=['Loose','Balanced','Strict'] if name=='all_leases' else list(next(iter(raw['radio'].values()))) if name=='all_protocols' else [name]
        for k in ('physical_starts','stale_executions','stale_linked_collisions_instabilities','all_collisions_instabilities','net_updates','direct_robot_updates','cascaded_robot_updates'):
            assert q[k]==sum(sum(u[m][k][0]) for u in raw['radio'].values() for m in methods)
    tr=d['scale_36_unbounded_hybmatch']['records']
    assert len(tr)==150 and len(tr)+episodes==d['verification']['attempts']
    assert sum(r['censored'] for r in tr)==d['scale_36_unbounded_hybmatch']['censored']
    assert all((r['decisions']==20000 and 'throughput' not in r) if r['censored'] else ('throughput' in r and r['decisions']<20000) for r in tr)
    camera=d['camera_price']
    assert len(camera['beliefs'])==313
    for k,v in camera['summary'].items():
        for idx,tol in enumerate(['0','1e-6','1e-4']):
            assert sum(a!=b for a,b in (rec['scores'][k]['chosen'][idx] for rec in camera['beliefs']))==v['switches_by_rtol'][tol]
        assert max(rec['scores'][k]['relative_gap'] for rec in camera['beliefs'])==v['max_relative_score_gap']
    for path in [J,M]:print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())
    print('PASS',combos,'policy cells',episodes,'regular episodes',len(tr),'uncapped',len(family),'paired families',len(md.splitlines()),'markdown lines')
if __name__=='__main__':check()
