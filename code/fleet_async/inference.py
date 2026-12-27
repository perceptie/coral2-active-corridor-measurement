"""benchmark paired-resampling protocol plus pooled update incidence and endpoint ratios."""
import numpy as np
from collections import defaultdict
from functools import lru_cache
B=10000
SEED=120226
rng=np.random.default_rng(SEED)
EP=rng.multinomial(50,np.full(50,.02),size=B)/50.
W={(side,n):rng.multinomial(n,np.full(n,1/n),size=B)/n for side in (0,1) for n in (1,3,5)}
def quant(u):
    return np.quantile(u,[.025,.975]).tolist()
def boot(x,side=0):
    if len(x)==1:return EP@x[0]
    return (EP@x.T*W[side,len(x)]).sum(1)
def estimate(x):
    r=dict(mean=float(x.mean()),paired_ci95=quant(EP@x.mean(0)))
    if len(x)>1:r.update(crossed_ci95=quant(boot(x)),weight_means=x.mean(1).tolist())
    return r
def rate(num,den,mul=100):
    assert np.sum(den)>0
    d=EP@den
    ok=d>0
    return dict(estimate=float(mul*np.sum(num)/np.sum(den)),paired_ci95=quant(mul*(EP@num)[ok]/d[ok]),valid_resamples=int(ok.sum()))
def signed_rank(d):
    assert len(d)==50
    nz=np.round(d,12)
    nz=nz[nz!=0]
    if not len(nz):return dict(p_exact=1.,nonzero_pairs=0,W_plus=0.,W_minus=0.)
    _,inv,c=np.unique(np.abs(nz),return_inverse=True,return_counts=True)
    # Doubled midranks are integers, total multiplicity <= 2^50.
    rank=(2*np.cumsum(c)-c+1)[inv]
    counts=np.zeros(int(rank.sum())+1,np.uint64);counts[0]=1
    for v in rank:counts[v:]+=counts[:-v]
    assert int(counts.sum())==2**len(nz)
    plus=int(rank[nz>0].sum());minus=int(rank.sum())-plus
    p=min(1.,2*int(counts[:min(plus,minus)+1].sum())/2**len(nz))
    return dict(p_exact=p,nonzero_pairs=len(nz),W_plus=plus/2.,W_minus=minus/2.)
def contrast(a,b,shared=False):
    d=a.mean(0)-b.mean(0)
    r=dict(delta=float(d.mean()),paired_ci95=quant(EP@d),**signed_rank(d))
    if len(a)>1 or len(b)>1:
        r['crossed_ci95']=quant(boot(a,0)-boot(b,0 if shared else 1))
    return r
def holm(records):
    prev=0.
    for i,r in enumerate(sorted(records,key=lambda r:r['p_exact'])):
        prev=max(prev,min(1.,r['p_exact']*(len(records)-i)))
        r.update(p_holm=prev,family_n=len(records))
def inference(t):
    families=defaultdict(list)
    results={}
    base=['throughput','retrieved','retrieval_pct','awar_pct','revisions_per_episode']
    lease=['Loose','Balanced','Strict']
    radio=[(a,b) for a in lease for b in ['Naive-Async','Global-Replan-Async']]+[('Loose','Balanced'),('Loose','Strict'),('Balanced','Strict'),('Global-Replan-Async','Naive-Async')]
    standard=[('PipeMatch','CORAL-v1'),('HybMatch','CORAL-v1'),('HybMatch','PipeMatch'),('HybMatch','Rule'),('PipeMatch','Rule'),('PipeMatch','DetPipe'),('CORAL-v1','Rule'),('DetPipe','CORAL-v1')]
    pairs={'main':standard+[(a,'HeteroMRTA-RL') for a in ('PipeMatch','CORAL-v1','HybMatch','Rule','DetPipe')],
           'blind':standard,'macro':standard,'large':[('PreciseHedge','DetPipe')],'stop':[('Stop','Shadow')],
           'scale':[('HybMatch-1ms','PipeMatch-1ms'),('PipeMatch-1ms','PipeMatch'),('PipeMatch','CORAL-v1'),('Strict','PipeMatch'),('HybMatch-1ms','CORAL-v1')],'radio':radio}
    for section,cells in t.items():
        result=results[section]={}
        for cell,methods in cells.items():
            out=result[cell]={}
            keys=base.copy()
            if section=='radio':keys+=['direct_revision_radius_pct','cascaded_revision_radius_pct','wasted_trips','physical_starts','stale_executions','all_collisions_instabilities','stale_linked_collisions_instabilities']
            if section=='scale':keys+=['latency_mean_ms','latency_p95_ms','decisions','throughput_per_robot','dispatch_s_per_episode']
            for a,b in pairs[section]:
                if b not in methods:continue
                name=f'{a} minus {b}'
                out[name]={}
                for key in keys:
                    u=methods[a][key];v=methods[b][key]
                    x=out[name][key]=contrast(u,v)
                    families[(section,name,key)].append(x)
                    if a=='HybMatch' and key=='throughput':
                        x['by_hyb_seed']={}
                        for j,seed in enumerate((101,202,303)):
                            y=x['by_hyb_seed'][str(seed)]=contrast(u[j:j+1],v)
                            families[(section,name,key,seed)].append(y)
    growth={}
    for method,lo in t['scale']['6x12'].items():
        hi=t['scale']['36x96'][method]
        d=growth[method]={}
        for k in [*base,'latency_mean_ms','latency_p95_ms','throughput_per_robot']:
            d[k]=contrast(hi[k],lo[k],shared=True)
            families[('endpoint growth',k)].append(d[k])
        for k in ['throughput','throughput_per_robot']:
            u=hi[k];v=lo[k]
            z=d[k+'_ratio']=rate(u.mean(0),v.mean(0),1.)
            if len(u)>1:z['crossed_ci95']=quant(boot(u)/boot(v))
    for rs in families.values():holm(rs)
    return results,growth
