"""Unified FLEET_DIR CPU evaluation. One deterministic simulation per policy, weight and episode."""
import os, sys, time, json, hashlib
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import hybmatch_dispatch as hyb
from hybmatch_dispatch import ROOT, SEEDS, load_policy
from fleet_core.core import MAIN, STRESS, BSC, PhysicalEnv, row, write
from fleet_core.physical import NODES
from fleet_core.pipe import Engine
from clocked_dispatch import ClockedEngine
from marl.env_wrapper import FULL, RULE, HET, TRAIN_SEEDS, EventEnv
from marl.baselines import greedy
from marl.mappo import snapshot, decide, setup_compute
from run_layer2_eval import checkpoint as load_checkpoint
import torch
checkpoint=partial(load_checkpoint, model_dir=hyb.CHECKPOINTS/'baseline_policies')
LARGE=BSC+[('Scout-Bottleneck','Balanced','batch')]
BLIND=BSC+[('Picker-Bottleneck','Balanced','batch')]
SIZES=[(6,12),(9,18),(15,30),(24,48),(36,96)]
CUTOFF=20000
def init():
    setup_compute('cpu')
    assert all(os.environ[k]=='1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError: pass
    torch.manual_seed(101)
    for cls in [FULL,HET]:
        for s in TRAIN_SEEDS if cls==FULL else SEEDS: checkpoint(ROOT,cls,'Combined',s,'cpu')
    for s in SEEDS:load_policy(s)
    # Burn-in excludes model loading, first forward and C++ library initialization.
    env=EventEnv(FULL,split='dev',cache_dir=str(ROOT/'scenes'))
    env.reset(seed=450100)
    for cls in [FULL,HET]:decide(checkpoint(ROOT,cls,'Combined',101,'cpu'),[snapshot(env,privileged=False)],'cpu')
    hyb.run_episode(BSC[0],450100,split='dev',policy=load_policy(101))
    NODES.clear()
def timed(r,times):
    a=np.asarray(times,float)
    assert len(a)==r['decisions']>0 and np.isfinite(a).all() and min(a)>0
    r.update(latency_mean_ms=float(a.mean()),latency_p95_ms=float(np.percentile(a,95)),retrieval_pct=100*r['retrieval_rate'],awar_pct=100*r['awar'],_ns=np.rint(a*1e6).astype(np.int64))
    assert abs(r['compute_ms_per_decision']-a.mean())<1e-7
    return r
def baseline(sc,ep,method='Rule',seed=0,n=9,m=18,raw=False):
    cls={'Rule':RULE,'CORAL-v1':FULL,'HeteroMRTA-RL':HET}[method]
    if cls==HET or raw:
        env=EventEnv(cls,n=n,m=m,team=sc[0],mix=sc[1],mode=sc[2],split='test',horizon=120. if sc[2]=='dynamic' else 90.,cache_dir=str(ROOT/'scenes'))
    else:env=PhysicalEnv(sc,'test',n,m,method=cls)
    env.reset(seed=ep)
    model=checkpoint(ROOT,cls,'Combined',seed,'cpu') if cls!=RULE else None
    times=[]
    while True:
        tic=time.perf_counter_ns()
        cmd=greedy(env) if model is None else decide(model,[snapshot(env,privileged=False)],'cpu')[0][0]
        times.append((time.perf_counter_ns()-tic)*1e-6)
        _,_,done,trunc,_=env.step(cmd)
        if done or trunc:break
    env.compute_seconds=sum(times)*.001
    return timed(dict(row(env,sc,ep,method),train_seed=seed,n=n,m=m),times)
class Censored(Exception):pass
class TraceEngine(Engine):
    def reset(self,**kwargs):
        self.gaps=[]; self.prev=[]; self.reversals=0; self.changes=0
        return super().reset(**kwargs)
    def advance(self,deadline):
        gap=deadline-self.time
        self.gaps.append(gap)
        if len(self.prev)==2 and 0<gap<.001:
            changed=(self.target!=self.prev[-1])&(self.target>=0)&(self.prev[-1]>=0)&(self.state==1)
            self.changes+=int(changed.sum())
            self.reversals+=int((changed&(self.prev[0]==self.target)).sum())
        self.prev=(self.prev+[self.target.copy()])[-2:]
        if len(self.times)>=CUTOFF:raise Censored()
        super().advance(deadline)
def pipeline(sc,ep,method='PipeMatch',seed=0,n=9,m=18,factor=1.):
    traced=method=='HybMatch-uncapped'
    floor=method.endswith('-1ms')
    cls=ClockedEngine if floor else TraceEngine if traced else Engine
    env=cls(sc,'test',n,m)
    try:
        r=hyb.run_episode(sc,ep,n=n,m=m,spatial_factor=factor,env_factory=lambda *a:env,method='DetPipe' if method=='DetPipe' else 'PipeMatch',policy=load_policy(seed) if seed else None)
        r.update(method=method,n=n,m=m,train_seed=seed,spatial_factor=factor)
        if floor:
            assert env.min_gap>=.001-1e-10 and env.decisions<=90001
            r.update(min_dispatch_gap_s=env.min_gap,deferred_wakes=env.deferred,decision_over_1ms_pct=100*float(np.mean(np.asarray(env.times)>1)))
            for key in ('travel_robot_s','observation_robot_s'):del r[key]
        r=timed(r,env.times)
    except Censored:
        d=env.metrics()
        r=dict(ep=ep,sc='/'.join(sc),method=method,train_seed=seed,n=n,m=m,censored=True,limit_decisions=CUTOFF,clock_s=env.time,decisions=len(env.times),revisions=env.counts['revisions'],retrieved_at_censoring=d['retrieved'],arrived_at_censoring=d['arrived'],physical_starts=sum(e[1]=='service_start' and e[4] in (1,2) for e in env.events),latency_mean_ms=np.mean(env.times),latency_p95_ms=np.percentile(env.times,95),_ns=np.rint(np.array(env.times)*1e6).astype(np.int64))
    if traced:
        a=np.asarray(env.gaps)
        assert len(a)==len(env.times) and min(a)>=0
        file=ROOT/'traces'/f'{ep}_{seed}.npz'
        np.savez_compressed(file,proposed_gap_s=a,decision_ms=env.times)
        r.update(censored=r.get('censored',False),trace=dict(path=str(file.relative_to(ROOT)),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),min_positive_s=a[a>0].min(),median_s=np.median(a),sub_us=int(((a>0)&(a<1e-6)).sum()),sub_ms=int(((a>0)&(a<.001)).sum()),zero=int((a==0).sum()),sub_ms_edge_changes=env.changes,sub_ms_aba=env.reversals))
    return r
def rollout(group,ep):
    if group.startswith('scale'):
        n,m=SIZES[int(group[-1])]
        sc=BSC[0]
        for s in TRAIN_SEEDS: yield baseline(sc,ep,'CORAL-v1',s,n,m)
        for method in ('PipeMatch','PipeMatch-1ms'):yield pipeline(sc,ep,method,0,n,m)
        for s in SEEDS:yield pipeline(sc,ep,'HybMatch-1ms',s,n,m)
        if n==36:
            for s in SEEDS:yield pipeline(sc,ep,'HybMatch-uncapped',s,n,m)
    elif group=='large':
        for sc in LARGE:
            for method in ('PreciseHedge','DetPipe'):yield pipeline(sc,ep,method,factor=2.5)
    else:
        for sc in dict(main=MAIN,asym=STRESS,blind=BLIND)[group]:
            yield baseline(sc,ep)
            for s in TRAIN_SEEDS:yield baseline(sc,ep,'CORAL-v1',s)
            for method in ('PipeMatch','DetPipe'):yield pipeline(sc,ep,method)
            for s in SEEDS:yield pipeline(sc,ep,'HybMatch',s)
            if group=='main':
                for s in SEEDS:yield baseline(sc,ep,'HeteroMRTA-RL',s)
def shard(group,ep,iterator):
    out=ROOT/'shards'/f'{group}_{ep}.json'
    if out.exists():return 'done',group,ep
    NODES.clear(); t=time.monotonic()
    rows=list(iterator)
    timers=[r.pop('_ns') for r in rows]
    np.save(out.with_suffix('.npy'),np.concatenate(timers),allow_pickle=False)
    write(out,rows)
    return group,ep,len(rows),round(time.monotonic()-t,2)
def do(job):
    group,ep=job
    result=shard(group,ep,rollout(group,ep))
    print(*result,flush=True)
    return result
def jobs(groups):
    return [(g,(9000000 if g=='blind' else 8000000)+e) for g in groups for e in range(50)]
def execute(fn,work,nworker):
    assert 1<=nworker<=48
    for directory in ('shards','traces','updates','tmp'):
        (ROOT/directory).mkdir(exist_ok=True)
    with ProcessPoolExecutor(nworker,mp_context=mp.get_context('fork'),initializer=init) as pool:
        results=list(pool.map(fn,work))
    print('all done',len(results))
if __name__=='__main__':
    execute(do,jobs(sys.argv[2:]),int(sys.argv[1]))
