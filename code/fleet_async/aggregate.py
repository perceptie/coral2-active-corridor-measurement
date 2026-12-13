"""Audit fleet shards, reconstruct paired cells and verify the serialized export."""
import hashlib,json
from collections import defaultdict,Counter
from itertools import product
import numpy as np
import sync
from sync import ROOT,MAIN,STRESS,BLIND,LARGE,BSC,SIZES,TRAIN_SEEDS,SEEDS
from radio_audit import OPERATING,METHODS,POINTS
from design import BASE_SCHED, validate_price
from archive import reference, historical_comparison, threshold_comparison
import verify
import inference as stats
DATA=ROOT/'meas_m2_fleet_async.json'
SYNC=['Rule','CORAL-v1','PipeMatch','DetPipe','HybMatch']
SCALE=['PipeMatch','PipeMatch-1ms','CORAL-v1','HybMatch-1ms','Strict']
GROUPS=['scale4','scale3','scale2','scale1','scale0','strict','main','asym','blind','large','stop','radio2','radio1','radio0']
BASE=['retrieved','arrived','throughput','retrieval_pct','awar','awar_pct','revisions_per_episode','decisions','makespan','latency_mean_ms','latency_p95_ms','dispatch_s_per_episode']
COUNTS=['physical_starts','stale_executions','stale_linked_collisions_instabilities','all_collisions_instabilities','net_updates','direct_robot_updates','cascaded_robot_updates','one_hop_robot_updates','one_hop_live_robot_updates','sent','dropped','lease_aborts','aborted_epoch','wasted_trips']
RAD=['direct_revision_radius_pct','direct_revision_max_robots','cascaded_revision_radius_pct','cascaded_revision_max_pct','one_hop_max_robots','one_hop_live_max_robots','batch_mean_ms','batch_p95_ms']
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    tmp=p.with_suffix('.tmp')
    try:
        tmp.write_text(json.dumps(data, separators=(',', ':'), ensure_ascii=False, allow_nan=False,
                                  default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()),
                       encoding='utf-8')
        verify.check(tmp)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
def scname(sc):return '/'.join(sc)
def netname(pt):return f'{pt[0]:g}s/{100*pt[1]:g}%'
def sid(n,m):return f'{n}x{m}'
def seeds(method):
    if method=='CORAL-v1':return TRAIN_SEEDS
    if method.startswith('HybMatch') or method=='HeteroMRTA-RL':return SEEDS
    return (0,)
def expected():
    return dict(main={scname(sc):SYNC+(['HeteroMRTA-RL'] if sc in MAIN else []) for sc in MAIN+STRESS},blind={scname(sc):SYNC for sc in BLIND},large={scname(sc):['PreciseHedge','DetPipe'] for sc in LARGE},stop={scname(sc):['Stop','Shadow'] for sc in MAIN},scale={sid(n,m):SCALE for n,m in SIZES},radio={scname(sc)+'@'+netname(pt):METHODS for sc in BSC for pt in POINTS})
def update_audit(r, group):
    team, _, mode = r['sc'].split('/')
    j = POINTS.index((r['delay'], r['drop']))
    name = f"{r['ep']}_{team}_{mode}_{r['n']}_{j}_{r['method']}.json"
    assert r['update_path'] == f'updates/{group}/{name}'
    path=ROOT/r['update_path']
    assert r['update_sha256']==sha(path)
    a=load(path);seqs=set();direct=[];reach=[];one=[];live=[]
    assert len(a['front'])==r['m'] and all(len(set(q))==3 for q in a['front'])
    assert all(len(q)==3 and set(q)<=set(range(r['n'])) for q in a['front'])
    for seq,t,bay,d,c,s,u in a['updates']:
        assert seq not in seqs and 0<=bay<r['m'] and np.isfinite(t)
        assert all(len(q)==len(set(q)) for q in (d,c,s,u))
        seqs.add(seq)
        assert len(d)<=3 and set(d)<=set(a['front'][bay]) and set(d)<=set(u)<=set(s)<=set(c)<=set(range(r['n']))
        if r['method'] in OPERATING:assert d==u
        direct.append(len(d));reach.append(len(c));one.append(len(s));live.append(len(u))
    assert len(seqs)==r['net_updates'] and sum(direct)==r['direct_robot_updates'] and sum(reach)==r['cascaded_robot_updates']
    assert sum(one)==r['one_hop_robot_updates'] and sum(live)==r['one_hop_live_robot_updates']
    assert max(one)==r['one_hop_max_robots'] and max(live)==r['one_hop_live_max_robots']
    assert max(direct)==r['direct_revision_max_robots'] and 100*max(reach)/r['n']==r['cascaded_revision_max_pct']
    assert abs(100*sum(direct)/len(seqs)/r['n']-r['direct_revision_radius_pct'])<1e-10
    assert abs(100*sum(reach)/len(seqs)/r['n']-r['cascaded_revision_radius_pct'])<1e-10
    assert Counter(zip(direct,reach))=={(d,c):w for d,c,w in r['reach_histogram']}
    assert sum(r['revision_triggers'].values())==r['revisions_per_episode']
    if r['method']!='Naive-Async':assert r['stale_executions']==r['stale_linked_collisions_instabilities']==0
def trace_audit(r, ns):
    verify.trace_key(r)
    t = r['trace']
    f = ROOT / t['path']
    assert sha(f) == t['sha256']
    with np.load(f, allow_pickle=False) as z:
        assert set(z.files) == {'proposed_gap_s', 'decision_ms'}
        gaps, times = z['proposed_gap_s'], z['decision_ms']
        assert gaps.shape == times.shape == ns.shape == (r['decisions'],)
        assert np.isfinite(gaps).all() and np.all(gaps >= 0)
        assert np.isfinite(times).all() and np.all(times > 0)
        assert np.array_equal(ns, np.rint(times*1e6).astype(np.int64))
        assert t['sub_us'] == int(((gaps > 0) & (gaps < 1e-6)).sum())
        assert t['sub_ms'] == int(((gaps > 0) & (gaps < .001)).sum())
        assert t['zero'] == int((gaps == 0).sum())
        assert t['min_positive_s'] == gaps[gaps > 0].min()
        assert t['median_s'] == np.median(gaps)
        # The last proposed interval is never consumed at the observation limit.
        if r['censored']:
            assert abs(sum(gaps[:-1])-r['clock_s']) < 1e-7
        else:
            assert gaps.sum() <= 90. + 1e-7
            if r['retrieved'] == r['arrived']:
                assert abs(gaps.sum()-r['makespan']) < 1e-7


def read_shards():
    data=defaultdict(dict);traces=[];hist=defaultdict(Counter);wall=defaultdict(list);count=Counter();updates=Counter()
    for g,ep in sync.jobs(GROUPS):
        p=ROOT/'shards'/f'{g}_{ep}.json'
        rows=load(p)
        a=np.load(p.with_suffix('.npy'),allow_pickle=False)
        assert a.dtype.kind=='i' and a.dtype.itemsize==8 and a.ndim==1 and (a>0).all() and sum(r['decisions'] for r in rows)==len(a)
        start=0
        for r in rows:
            assert ep==r['ep'] and type(r['decisions']) is int and r['decisions']>0
            n,m=r['n'],r['m'];method=r['method']
            ns=a[start:start+r['decisions']];start+=r['decisions']
            assert abs(ns.mean()*1e-6-r['latency_mean_ms'])<1e-8 and abs(np.percentile(ns,95)*1e-6-r['latency_p95_ms'])<1e-8
            section='scale' if g.startswith('scale') or g=='strict' else 'radio' if g.startswith('radio') else 'main' if g=='asym' else g
            cell=r['sc']
            if section=='scale':
                assert cell==scname(BSC[0]);cell=sid(n,m)
                assert (method=='Strict') == (g=='strict')
                if method=='Strict':assert (r['delay'],r['drop'])==POINTS[3]
                else:assert (n,m)==SIZES[int(g[-1])]
            else:assert (n,m)==(9,18)
            if g in ('main','asym'):
                assert cell in map(scname, MAIN if g=='main' else STRESS)
            if section=='radio':
                assert (r['delay'],r['drop']) in POINTS
                assert cell==scname(BSC[int(g[-1])]);cell+='@'+netname((r['delay'],r['drop']))
            if section=='large':assert r['spatial_factor']==2.5
            if method=='HybMatch-uncapped':
                assert g == 'scale4' and (n,m)==(36,96) and sync.CUTOFF == 20000
                trace_audit(r, ns)
                traces.append(r);count['uncapped']+=1;continue
            assert abs(100*r['retrieved']/r['arrived']-r['retrieval_pct'])<1e-8 and 0<=r['retrieval_pct']<=100 and r['awar_pct']>=0
            assert abs(r['throughput']-60*r['retrieved']/r['makespan'])<1e-8
            assert r['revisions_per_episode']>=0
            if method.endswith('-1ms'):assert r['min_dispatch_gap_s']>=.001-1e-10 and r['decisions']<=90001
            key=(section,cell,method);idx=(r['train_seed'],ep)
            if section=='radio' or method=='Strict':
                update_audit(r, g)
                updates[section]+=r['net_updates']
                hist[key].update({(d,c):w for d,c,w in r['reach_histogram']})
            r['throughput_per_robot']=r['throughput']/n
            r['dispatch_s_per_episode']=float(ns.sum()*1e-9)
            assert idx not in data[key]
            data[key][idx]=r
            wall[key].append(ns)
            count[section]+=1
        assert start==len(a)
    print('Audited rows',count,'updates',updates)
    assert count==Counter(main=10000,blind=2200,stop=800,large=400,radio=3750,scale=2750,uncapped=150)
    assert {(r['train_seed'],r['ep']) for r in traces}==set(product(SEEDS,range(8000000,8000050)))
    return data,wall,hist,traces,count,updates
def rates(u,n):
    den=np.asarray(u['net_updates']).sum(0)
    r=dict(episodes=u['net_updates'].size,**{k:int(u[k].sum()) for k in COUNTS})
    r.update(total_revisions=int(u['revisions_per_episode'].sum()),direct_revision_max_robots=int(u['direct_revision_max_robots'].max()),cascaded_revision_max_pct=float(u['cascaded_revision_max_pct'].max()),one_hop_max_robots=int(u['one_hop_max_robots'].max()),one_hop_live_max_robots=int(u['one_hop_live_max_robots'].max()))
    for k in ['direct','cascaded']:
        q=stats.rate(u[k+'_robot_updates'].sum(0),n*den)
        r[k+'_revision_radius_pct']=q['estimate'];r[k+'_revision_radius_ci95']=q['paired_ci95']
    for k in ['revisions_per_episode','awar_pct','throughput','retrieved','retrieval_pct']:
        q=stats.estimate(u[k].mean(0,keepdims=True))
        r[k]=q['mean'];r[k+'_ci95']=q['paired_ci95']
    return r
def summarize(data,wall,hist):
    tables={};results={};cells=0;weights=0
    for section,scenario in expected().items():
        tables[section]={};results[section]={}
        for cell,methods in scenario.items():
            t=tables[section][cell]={};summary=results[section][cell]={'methods':{}}
            for method in methods:
                key=(section,cell,method);by=data.pop(key);ws=seeds(method)
                eps=range(9000000,9000050) if section=='blind' else range(8000000,8000050)
                assert set(by)==set(product(ws,eps)),(section,cell,method,len(by))
                cells+=1;weights+=len(ws)
                n=next(iter(by.values()))['n']
                keys=[*BASE,'throughput_per_robot']
                if section=='radio' or method=='Strict':keys+=COUNTS+RAD
                if section=='stop':keys+=['early_services','view_calls']
                if section=='radio' or method=='Strict':
                    for r in by.values():
                        for trigger in ['live_swap','expired','other_one_hop','intent','local']:
                            r['revisions_'+trigger]=r['revision_triggers'].get(trigger,0)
                    keys+=['revisions_live_swap','revisions_expired','revisions_other_one_hop','revisions_intent','revisions_local']
                if 'hedge_depart' in next(iter(by.values())):keys+=['hedge_depart','hedge_hit','hedge_miss','hedge_unresolved','compute_with_posterior_ms']
                if method.endswith('-1ms'):keys+=['deferred_wakes','min_dispatch_gap_s','decision_over_1ms_pct']
                x=t[method]={k:np.array([[by[w,e][k] for e in eps] for w in ws]) for k in keys}
                assert all(v.shape==(len(ws),50) and np.isfinite(v).all() for v in x.values())
                times=np.concatenate(wall.pop(key))
                host=dict(decisions=len(times),mean_ms=float(times.mean()*1e-6),p95_ms=float(np.percentile(times,95)*1e-6))
                assert len(times)==x['decisions'].sum()
                v=summary['methods'][method]=dict(episodes=50*len(ws),train_seeds=list(ws),mean={k:float(a.mean()) for k,a in x.items()},host_latency=host,estimates={k:stats.estimate(x[k]) for k in ['throughput','throughput_per_robot','retrieved','retrieval_pct','awar_pct','revisions_per_episode','latency_mean_ms','latency_p95_ms']})
                if section=='radio' or method=='Strict':
                    v['pooled']=rates(x,n)
                    v['reach_histogram']=[[d,c,w] for (d,c),w in sorted(hist[key].items())]
                    assert sum(w for _,_,w in v['reach_histogram'])==v['pooled']['net_updates']
                if section=='large' and method=='PreciseHedge':
                    hit=x['hedge_hit'][0];dep=x['hedge_depart'][0];miss=x['hedge_miss'][0];unresolved=x['hedge_unresolved'][0]
                    assert (hit+miss+unresolved==dep).all()
                    v['hit_rate']=dict(correct=int(hit.sum()),departures=int(dep.sum()),missed=int(miss.sum()),unresolved=int(unresolved.sum()),**stats.rate(hit,dep))
                if method.endswith('-1ms'):v['min_dispatch_gap_s']=float(x['min_dispatch_gap_s'].min())
    assert cells==232 and weights==398 and not data and not wall,(cells,weights,len(data))
    # These are independently run duplicates. Method names and timing units are identical.
    for ref,cur,methods in [(tables['main'][scname(BSC[0])],tables['scale']['9x18'],['CORAL-v1','PipeMatch']),(tables['radio'][scname(BSC[0])+'@3s/15%'],tables['scale']['9x18'],['Strict'])]:
        for method in methods:
            for k in ['throughput','retrieved','arrived','awar','revisions_per_episode','decisions']+(['direct_robot_updates','cascaded_robot_updates','physical_starts','stale_executions'] if method=='Strict' else []):
                assert np.array_equal(ref[method][k],cur[method][k]),(method,k)
    table=tables['macro']={'16-scenario macro':{}}
    macro=results['macro']={'16-scenario macro':{'methods':{}}}
    for method in SYNC:
        x=table['16-scenario macro'][method]={k:np.mean([m[method][k] for m in tables['main'].values()],axis=0) for k in BASE}
        macro['16-scenario macro']['methods'][method]={'mean':{k:float(v.mean()) for k,v in x.items()},'estimates':{k:stats.estimate(v) for k,v in x.items()}}
    return tables,results,cells,weights
def pooled_radio(t):
    def pool(methods):
        entries=[m[a] for m in t['radio'].values() for a in methods]
        u={k:np.vstack([x[k] for x in entries]) for k in entries[0]}
        return rates(u,9)
    pooled={m:pool([m]) for m in METHODS}
    pooled['all_leases']=pool(OPERATING)
    pooled['all_protocols']=pool(METHODS)
    assert pooled['all_protocols']['episodes']==3750 and pooled['all_leases']['episodes']==2250
    assert pooled['all_leases']['stale_executions']==0 and pooled['all_leases']['direct_revision_max_robots']<=3
    return pooled
def nominal(records):
    by = {}
    for seed in SEEDS:
        rows = sorted((r for r in records if r['train_seed'] == seed), key=lambda r: r['ep'])
        done = [r for r in rows if not r['censored']]
        censored = [r['ep'] for r in rows if r['censored']]
        entry = by[str(seed)] = dict(n=len(rows), completed=len(done), censored=len(censored),
                                     censored_seeds=censored)
        if done:
            entry['completed_only_throughput'] = float(np.mean([r['throughput'] for r in done]))
    return dict(limit_dispatches=sync.CUTOFF, n=len(records), by_weight=by,
                censored=sum(r['censored'] for r in records), records=records,
                historical_threshold_audit=threshold_comparison(records),
                definition='At the 20000th uncapped decision, before the proposed interval. '
                'Prefix metrics never count as endpoints. Completed-only means condition on '
                'completion and are omitted for weights with no completions. No imputation.')


def manifest():
    files={}
    patterns=['shards/*.json','shards/*.npy','traces/*.npz','updates/*/*.json','price.json','parity.json','historical_rule.json']
    # Preserve the cache manifest on execution hosts. Raw exports omit regenerable scenes.
    if (ROOT/'scenes').exists():
        patterns.append('scenes/*/*.json')
    for g in patterns:
        rel=[p for p in sorted(ROOT.glob(g))]
        assert rel
        files[g]=dict(count=len(rel),sha256=hashlib.sha256(''.join(f'{p.relative_to(ROOT)} {sha(p)}\n' for p in rel).encode()).hexdigest())
    return files
def assemble():
    import check_inputs
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    source=check_inputs.env()
    price=load(ROOT/'price.json')
    validate_price(price)
    ref=reference()
    audit=historical_comparison()
    data,wall,hist,traces,count,updates=read_shards()
    t,r,cells,weights=summarize(data,wall,hist)
    print('Validated',cells,'policy cells',weights,'weight cells')
    print('Historical MIP only',ref['pooled']['episodes'],'episodes')
    contrasts,growth=stats.inference(t)
    for sec,rows in contrasts.items():
        for sc,items in rows.items():r[sec][sc]['contrasts']=items
    print('Paired inference passed')
    radio=pooled_radio(t)
    clock=nominal(traces)
    inputs=manifest()
    assert inputs['shards/*.json']['count']==inputs['shards/*.npy']['count']==700
    assert inputs['traces/*.npz']['count']==150 and inputs['updates/*/*.json']['count']==4000
    methods=dict(host_latency='perf_counter_ns wall time. Pooled individual calls across all episodes and weights for primary mean_ms and p95_ms (linear quantile). Raw latency_mean_ms and latency_p95_ms are per episode. Their CI and contrasts use the equal-episode estimand. All measured on one host in single-thread CPU workers in a shared multi-job environment. No isolated CPU, hard real-time guarantee, radio wait, sensor, simulation or rendering cost.',
        decision_units='Rule: greedy. CORAL-v1 and HeteroMRTA-RL: unprivileged actor snapshot plus deterministic decide on CPU. PipeMatch/DetPipe/HybMatch: one schedule call, including matching and any edge forward pass. benchmark posterior updates are outside the scheduler timer and compute_with_posterior_ms adds them back. Async: one local propose call including rejected proposals. Batch timings are separate. These scopes use distinct native controller epochs.',
        metrics='throughput = 60 * completed / makespan, items/min. A completed batch retrieving every arrival uses last retrieval time, otherwise 90 s batch / 120 s dynamic. retrieval_pct is the mean of episode fractions, not pooled. AWAR uses original wasted skill bits / dispatched bits. Throughput per robot divides by n. Physical starts include Clear and Grasp. Collisions/instabilities counted at service completion with the benchmark collision_energy, approach/withdrawal collision, unstable_contact and target_tipped predicates.',
        direct='Each source is one immutable bay Belief sequence ID, including zero reach. An accepted single-hop live en-route retarget to that updated bay is direct only after the lease repair branch passes the improvement threshold, with a valid, unblocked and unexpired incumbent. Exclude expiration, cancellation, invalidation, completion and Intent deliveries. Check bay identity and membership before adding any lease robot. Every update is independently rechecked against its three-robot eligibility list. For ungated controls direct is the comparable within-neighborhood subset of single-hop live swaps, not a cap on those controllers. Full one-hop counts are also recorded.',
        cascaded='For every source count distinct previously moving robots accepting a change (including cancel, invalidation and downstream Intent changes) with that cause ID as in benchmark blast. It contains direct revisions. This tracks message ancestry, not a causal counterfactual. The per-update remote log contains source ID, timestamp, bay, robot lists and eligibility sets. Histograms are [direct robot count, cascaded robot count, number of updates].',
        weighting='Per episode or pooled per cell: 100 * sum of distinct robots reached per source / (n * emitted source updates). Direct maximum in robots, cascade maximum in % of n. Cell pooled and lease_matrix_counts use update weighting. Contrasts for radii pair per-episode percentages. Pooled summaries across conditions keep common episode IDs in each bootstrap draw. Scaling Strict reruns are excluded from the 3750 radio rows.',
        clock='Unmodified event clock unless -1ms. The 1 ms floor applies to dispatch intervals in simulated time and preserves intervening physical event times. HybMatch-uncapped at 36x96 has no floor and a common pre-advance 20000-dispatch observation limit. All diagnostic traces and censored prefixes are retained separately.',
        design_laws='BASE_SCHED fixed candidate 0 for Stop/Shadow. Camera intervention uses original reciprocal prices plus a separate clip-endpoint sensitivity. At 2.5x scale PreciseHedge is benchmark PipeMatch with the frozen logistic posterior, not a new learned model. All depots, bay coordinates and side length scale by 2.5 with fixed service durations and speeds. Correct / departures uses all departures including unresolved at horizon for the same scenario and split.')
    design=dict(heldout=[8000000,8000049],blind=[9000000,9000049],dev2=[460110,460115],weights={'CORAL-v1':TRAIN_SEEDS,'HeteroMRTA-RL':SEEDS,'HybMatch':SEEDS},scenarios=expected(),asymmetric=[scname(sc) for sc in STRESS],scale_sizes=SIZES,radio_points=POINTS,lease_operating_repair_ttlService_ttlGuard=OPERATING,hyb_params=sync.hyb.PARAMS,e2_params=BASE_SCHED,split='Phase-1 test Cantor geometry IDs, keyed by absolute episode, slot and generation. Blind seeds disjoint from heldout. Single-bay physical prefixes memoized only within a seed and keyed by geometry, clutter, sensor and action history. No cached evaluation outcomes as input.')
    inference=dict(resamples=stats.B,rng_seed=stats.SEED,confidence='Unadjusted percentile 95% using common 50-episode multinomial resamples. First average frozen weights within episode. Crossed intervals additionally resample the weights independently across methods and jointly across sizes of the same method. Macro averages 16 scenarios equally before episode resampling.',signed_rank='Exact two-sided conditional sign permutation Wilcoxon. Round paired differences to 12 decimal places, discard zeros, double tied midranks and count all sign sums by dynamic programming. Two times the inclusive smaller tail, capped at 1.',holm='Step-down Holm per suite, ordered method pair and metric across eligible scenarios or network cells. Main includes 16 benchmark scenarios, HeteroMRTA-RL only 8. Blind 4, Stop 8, enlarged 4, scaling 5 and radio 15. Endpoint growth family across the five controller/clock combinations. Individual Hyb weights separate. Alpha 0.05.',axes='raw[section][scenario][method][metric][weight index][episode index]. Weight order in each method train_seeds, [0] denotes deterministic. Ascending 50 paired episode IDs. For update maxima and update-weighted percentages use methods[method].pooled. For host latency use methods[method].host_latency. Uncapped diagnostics in scale_36_unbounded_hybmatch.records.')
    return dict(study='CORAL-2.0 fleet and asynchronous dispatch',design=design,methodology=methods,inference=inference,environment=source,source_manifests=inputs,verification=dict(rollouts_by_suite=dict(count),attempts=sum(count.values()),policy_cells=cells,weight_cells=weights,diagnostic_weight_cells=3,missing_cells=0,nonfinite_values=0,source_updates_checked=dict(updates),same_seed_independent_reruns='9x18 main vs scaling PipeMatch and CORAL-v1, and radio vs scaling Strict: exact physical, decision and revision parity.',archive_comparison=audit),camera_price=price,mip_oracle=ref,results=r,scale_endpoint=growth,scale_36_unbounded_hybmatch=clock,lease_matrix_counts=radio,raw={k:v for k,v in t.items() if k!='macro'})
if __name__=='__main__':
    result=assemble()
    write(DATA,result)
    print(DATA,DATA.stat().st_size,sha(DATA))
