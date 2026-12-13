"""Original selected BASE_SCHED scheduler and common-belief price interventions."""
import sync
from fleet_core.core import MAIN, ROOT, write, row
from fleet_core.physical import Slot, NODES
from fleet_core.calibrate import slot_key
from coral.config import SimConfig
from marl.env_wrapper import MIX
from e2.fleet import FleetEnv,schedule
from time import perf_counter_ns
from collections import Counter
import numpy as np
BASE_SCHED=dict(warp=1.,min_p=.56,risk=5.,hedge=.57,preserve=.42)
def stop_episode(sc,ep,method):
    env=FleetEnv(*sc,method,'test',BASE_SCHED)
    env.reset(seed=ep)
    times=[]
    while True:
        t=perf_counter_ns()
        cmd=schedule(env)
        times.append((perf_counter_ns()-t)*1e-6)
        _,_,done,trunc,_=env.step(cmd)
        if done or trunc:break
    env.compute_seconds=sum(times)*.001
    return sync.timed(dict(row(env,sc,ep,method),**env.extras(),n=9,m=18,train_seed=0),times)
def select(score,rtol):
    top=score.max()
    return int(np.flatnonzero(score>=top-rtol*max(1.,abs(top)))[0])
def price():
    rows=[]; tols=[0.,1e-6,1e-4]
    # Original BASE_SCHED ratios are inside the clipping interval. Audit the clipping endpoints separately.
    for ep in range(460110,460116):
        for m in range(18):
            s=Slot(SimConfig(),slot_key('dev2',ep,m,0,MIX['Balanced']))
            while not s.node.cert and not s.node.closed and s.node.raw[0] and len(s.path)<6:
                loc,sp=s.node.local,s.node.spectra
                results={}
                for tag,logw in [('registered',np.log(4.)),('clip_endpoints',2.)]:
                    w=np.exp(np.clip(logw,-2.,2.))
                    for f in (.2,0.):
                        a=sp@np.array([1/w,w],np.float32)
                        b=sp@np.array([w,1/w],np.float32)
                        if f:a=a+f*loc;b=b+f*loc
                        h,l=select(a,0),select(b,0)
                        gap=max(float((a[h]-a[l])/max(1.,abs(a[h]))),float((b[l]-b[h])/max(1.,abs(b[l]))))
                        results[f'{tag}_F{f}']=dict(relative_gap=gap,chosen=[[select(a,t),select(b,t)] for t in tols])
                rows.append(dict(episode=ep,bay=m,prefix=list(s.path),scores=results))
                s.primitive(0,'cdg','attr')
        NODES.clear()
    assert len(rows)==313
    summary={}
    for key in rows[0]['scores']:
        group=[r['scores'][key] for r in rows]
        switches=[sum(r['chosen'][j][0]!=r['chosen'][j][1] for r in group) for j in range(3)]
        summary[key]=dict(n=len(rows),raw_switches=switches[0],switches_by_rtol=dict(zip(['0','1e-6','1e-4'],switches)),max_relative_score_gap=max(r['relative_gap'] for r in group))
    result=dict(dev2=[460110,460115],n_by_episode=dict(Counter(r['episode'] for r in rows)),log_weight_clip=[-2.,2.],registered=[[.25,4.],[4.,.25]],clip_endpoints=[[np.exp(-2.),np.exp(2.)],[np.exp(2.),np.exp(-2.)]],rtol=tols,definition='float32, smallest view index within rtol times max(1, abs(best score)). Gap is maximum of reciprocal normalized regrets between raw winners. Common unpriced local view trajectory, at most six prefixes per bay. Endpoints are additional sensitivity only.',summary=summary,beliefs=rows)
    write(ROOT/'price.json',result)
    print(summary)
if __name__=='__main__':price()
