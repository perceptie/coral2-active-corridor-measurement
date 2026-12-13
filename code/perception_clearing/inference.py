"""Paired bootstrap and finite-binomial inference. Only numpy + standard library."""
from collections import defaultdict, Counter
from functools import lru_cache
from math import comb, sqrt
from statistics import NormalDist
import numpy as np

B=20000
BS_SEED=97041
Z95=NormalDist().inv_cdf(.95)

def mean(xs):return float(np.mean(xs)) if len(xs) else None

def ratio(x,n):return x/n if n else None

def ci(x):return np.quantile(x,[.025,.975]).tolist()

@lru_cache(maxsize=4096)
def exact_p(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,k) for k in range(min(w,l)+1))/(2**n))

@lru_cache(maxsize=4096)
def cp_upper(k,n):
    if not n:return None
    if k==n:return 1.
    # One-sided exact inversion of P_p(Binomial(n,p) <= k) = 0.05.
    lo,hi=0.,1.
    for _ in range(68):
        p=(lo+hi)/2
        cdf=sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if cdf>.05:lo=p
        else:hi=p
    return hi

def wilson(k,n):
    if not n:return None
    p=k/n
    z=Z95
    return min(1.,(p+z*z/(2*n)+z*sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n))

@lru_cache(maxsize=24)
def indices(strata):
    rng=np.random.default_rng(BS_SEED)
    labels=np.array(strata)
    idx=[]
    for s in sorted(set(strata)):
        group=np.flatnonzero(labels==s)
        idx.append(rng.choice(group,size=(B,len(group))))
    return np.column_stack(idx).astype(np.int16)

def paired_draws(rows):
    """Rows ordered by (seed, regime). Retain all members of each D/V/B triplet."""
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['seed']].append(i)
    sorted_groups=[g for _,g in sorted(groups.items())]
    assert len(set(map(len,sorted_groups)))==1
    strata=tuple(rows[g[0]]['sku'] for g in sorted_groups)
    return indices(strata),np.array(sorted_groups)

def order(rows):return sorted(rows,key=lambda r:(r['seed'],r['regime']))

def align(x,y):
    x,y=order(x),order(y)
    for k in ('seed','regime','sku','scene_sha256','frame0_sha256','protocol','sensor'):
        assert [r[k] for r in x]==[r[k] for r in y],k
    return x,y

def paired(x,y,metric):
    x,y=align(x,y)
    idx,groups=paired_draws(x)
    d=np.array([int(metric(a))-int(metric(b)) for a,b in zip(x,y)])
    w,l=int((d==1).sum()),int((d==-1).sum())
    diff=100*d[groups].mean(1)[idx].mean(1)
    return dict(n=len(x),sampling_units=len(groups),wins=w,losses=l,delta_pp=100*d.mean(),
                ci95_pp=ci(diff),exact_mcnemar_p=exact_p(w,l))

def median_pair(x,y):
    x,y=align(x,y)
    idx,groups=paired_draws(x)
    a=np.array([r['anchor_error_mm'] for r in x])
    b=np.array([r['anchor_error_mm'] for r in y])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    median_diff=[]
    paired_diff=[]
    for batch in np.array_split(idx,10):
        draw=groups[batch].reshape(len(batch),-1)
        p,q=a[draw],b[draw]
        median_diff.extend(np.median(p,1)-np.median(q,1))
        paired_diff.extend(np.median(p-q,1))
    return dict(n=len(x),sampling_units=len(groups),median_difference_mm=np.median(a)-np.median(b),
                ci95_mm=ci(median_diff),median_paired_differences_mm=np.median(a-b),
                paired_differences_ci95_mm=ci(paired_diff))

@lru_cache(maxsize=4)
def seed_frequencies(n):
    idx=indices(('cal',)*n)
    return np.bincount((idx+n*np.arange(B)[:,None]).ravel(),minlength=B*n).reshape(B,n)

def score(data):
    """Per-seed counts of positives and eligible trials; Wilson is marginal."""
    obs=np.asarray(data,int)
    k,n=map(int,obs.sum(0))
    assert np.all((obs[:,0]>=0)&(obs[:,0]<=obs[:,1]))
    seeds=int((obs[:,1]>0).sum())
    any_hit=int((obs[:,0]>0).sum())
    estimate=dict(hits=k,zeros=n-k,opportunities=n,contributing_seeds=seeds,any_hit_seeds=any_hit,
                mu=ratio(k,n),wilson_upper95=wilson(k,n),seed_any_hit_cp_upper95=cp_upper(any_hit,seeds),
                seed_any_hit_rate=ratio(any_hit,seeds),seed_bootstrap_upper95=None,
                zero_denom_bootstrap_draws=0)
    if n:
        sample=seed_frequencies(len(data))@obs
        ok=sample[:,1]>0
        estimate.update(seed_bootstrap_upper95=float(np.quantile(sample[ok,0]/sample[ok,1],.95)),
                       zero_denom_bootstrap_draws=int((~ok).sum()))
    return estimate

def basic(rows,interval=True):
    n=len(rows)
    views=[r['views'] for r in rows]
    success=[r['success'] for r in rows]
    v=[r for r in rows if r['regime']=='V']
    dv=[r for r in rows if r['regime'] in ('D','V')]
    b=[r for r in rows if r['regime'] in ('B','B-1','B-2')]
    bdetect=sum(r['first_closed'] is not None for r in b)
    vfalse=sum(r['first_closed'] is not None for r in v)
    clears=sum(r['clears'] for r in dv)
    result=dict(n=n,retrieved=sum(success),retrieval_rate=mean(success),mean_views=mean(views),
                mean_clears=mean([r['clears'] for r in rows]),mean_elapsed_s=mean([r['elapsed_s'] for r in rows]),
                mean_disturbance=mean([r['disturbance'] for r in rows]),statuses=dict(Counter(r['status'] for r in rows)))
    if v:
        result.update(v_false=vfalse,v_n=len(v),v_false_rate=vfalse/len(v),v_false_exact_upper95=cp_upper(vfalse,len(v)))
    if b:
        result.update(b_detected=bdetect,b_n=len(b),b_detection_rate=bdetect/len(b),
                      b_detected_within_two_views=sum(r['first_closed'] in (1,2) for r in b))
    if dv:
        result.update(dv_n=len(dv),dv_with_unnecessary_clear=sum(r['clears']>0 for r in dv),
                      unnecessary_clears=clears,mean_unnecessary_clears=clears/n,
                      mean_unnecessary_clears_dv=clears/len(dv))
    if interval:
        idx,group=paired_draws(rows)
        result.update(retrieval_ci95=ci(np.array(success)[group].mean(1)[idx].mean(1)))
    return result

def latency(values):
    return dict(n=len(values),mean_ms=mean(values),p95_ms=float(np.quantile(values,.95)) if values else None)

def timing(rows):
    return dict(plans_2step=sum(r['chain_plans'] for r in rows),
                verified_second_strokes=sum(r['second_steps'] for r in rows),
                episodes_with_plan=sum(r['chain_plans']>0 for r in rows),
                episodes_with_verified_second=sum(r['second_steps']>0 for r in rows),
                dep_search=latency([t for r in rows for t in r['dep_search_ms']]),
                full_planner=latency([t for r in rows for t in r['planner_ms']]),
                policy_act=latency([t for r in rows for t in r['policy_ms']]),
                mean_total_policy_per_bay_ms=mean([sum(r['policy_ms']) for r in rows]))
