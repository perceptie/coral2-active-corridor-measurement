"""Separate neighborhood opportunities from the downstream benchmark intention reach."""
import sync
from sync import ROOT, SIZES, BSC, MAIN, timed, execute, shard, jobs
import json,sys,time,hashlib
from collections import Counter
import numpy as np
from fleet_core.core import write
from fleet_core.radio import Radio, PROTOCOLS, POINTS
from async_lease_runner import run_episode, OPERATING
from design import stop_episode
METHODS=PROTOCOLS[:2]+list(OPERATING)
def radio_episode(sc,ep,method,point=(3.,.15),n=9,m=18,logdir=None):
    setting=method if method in OPERATING else 'Strict'
    protocol=PROTOCOLS[-1] if method in OPERATING else method
    instances=[]
    def make(*args):
        env=Radio(*args)
        instances.append(env)
        return env
    r=run_episode(sc,ep,setting=setting,point=point,n=n,m=m,protocol=protocol,env_factory=make)
    env,=instances
    assert np.all(env.front.sum(1)==min(3,n))
    assert sum(env.revision_triggers.values())==r['revisions_per_episode']
    assert sum(e[1]=='service_start' and e[4] in (1,2) for e in env.events)==r['physical_starts']
    dm=[];cm=[];sm=[];um=[];updates=[]
    for seq in sorted(env.belief_ids):
        src=env.source_msg[seq]
        dr=env.direct[seq]; cr=env.blast[seq]; sr=env.singlehop[seq]; ur=env.eligible_swaps[seq]
        assert dr<=ur<=sr<=cr and len(dr)<=3 and all(env.front[src.bay,i] for i in dr)
        if method in OPERATING:assert dr==ur
        dm.append(len(dr));cm.append(len(cr));sm.append(len(sr));um.append(len(ur))
        updates.append([seq,src.t,src.bay,sorted(dr),sorted(cr),sorted(sr),sorted(ur)])
    assert len(dm)==r['net_updates']>0 and abs(sum(cm)/n-r['blast_sum'])<1e-8
    assert abs(max(cm)/n-r['blast'])<1e-12
    if method!='Naive-Async': assert r['stale_executions']==r['stale_collision']==0
    if logdir:
        path=ROOT/'updates'/logdir/f'{ep}_{sc[0]}_{sc[2]}_{n}_{POINTS.index(point)}_{method}.json'
        path.parent.mkdir(exist_ok=True)
        write(path,dict(columns=['seq','time','bay','direct','cascaded','all_one_hop','one_hop_live_swaps'],front=[np.flatnonzero(a).tolist() for a in env.front],updates=updates))
        r.update(update_path=str(path.relative_to(ROOT)),update_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    r.update(method=method,n=n,m=m,train_seed=0,stale_linked_collisions_instabilities=r['stale_collision'],all_collisions_instabilities=r['all_collision'],
        direct_robot_updates=sum(dm),cascaded_robot_updates=sum(cm),one_hop_robot_updates=sum(sm),one_hop_live_robot_updates=sum(um),
        one_hop_max_robots=max(sm),one_hop_live_max_robots=max(um),
        direct_revision_radius_pct=100*sum(dm)/(n*len(dm)),direct_revision_max_robots=max(dm),
        cascaded_revision_radius_pct=100*sum(cm)/(n*len(cm)),cascaded_revision_max_pct=100*max(cm)/n,
        revision_triggers=dict(env.revision_triggers),reach_histogram=[[d,c,w] for (d,c),w in sorted(Counter(zip(dm,cm)).items())])
    return timed(r,env.local_ms)
def run_group(group,ep):
    if group=='strict':
        for n,m in SIZES[::-1]:yield radio_episode(BSC[0],ep,'Strict',n=n,m=m,logdir=group)
    elif group=='stop':
        for sc in MAIN:
            for method in ['Stop','Shadow']:yield stop_episode(sc,ep,method)
    else:
        sc=BSC[int(group[-1])]
        for point in POINTS:
            for method in METHODS:
                yield radio_episode(sc,ep,method,point,logdir=group)
def do(job):
    group,ep=job
    result=shard(group,ep,run_group(group,ep))
    print(*result,flush=True)
    return result
if __name__=='__main__':
    execute(do,jobs(sys.argv[2:]),int(sys.argv[1]))
