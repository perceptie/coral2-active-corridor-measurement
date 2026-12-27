from collections import Counter
import heapq,time
import numpy as np
from .assignment import linear_sum_assignment
from .posterior import coded
from .core import PhysicalEnv,COEF,predictors,row
from marl.env_wrapper import EventEnv
DUR=np.array([1.6,4.,3.])
# Development-only grid. Later test evaluation reads the locked choices.
GRID=[dict(stage=a,travel=b,shadow=c,wait=w,threshold=h,repair=z)
      for a,b,c,w,h,z in [(1.2,1.,.20,.5,.75,1.),(2.2,1.,.35,1.,.82,1.8),(3.5,.9,.50,1.5,.90,2.5)]]
def want(node,available):
    k=2 if node.cert else 1 if node.closed else 0
    return k if available[k] else -1

def _probability(node):
    from decimal import Decimal, localcontext
    # Keep the fitted features and weights. Evaluate noninteger functions and
    # the short dot product in one specified precision before conversion.
    with localcontext() as ctx:
        ctx.prec = 55
        features = [Decimal.from_float(float(v)) for v in predictors(node)]
        features[2] = Decimal(1 + int(node.min_unknown)).ln() / 6
        score = sum(x * Decimal.from_float(float(w)) for x, w in zip(features, COEF))
        return float(1 / (1 + (-score).exp()))

class Engine(PhysicalEnv):
    def reset(self,*,seed,options=None):
        self.kind=['']*self.n
        self.stage=np.full(self.m,-1,int)
        self.prob=np.zeros(self.m);self.hp=np.full(self.m,.5);self.posterior_ms=0.
        self.epoch=np.zeros(self.m,int)
        self.cnt=Counter()
        self.dep_pos=np.zeros((self.n,2))
        self.match_times=[]; self.times=[]
        self.agent_credit=np.zeros(self.n,np.float32)
        return super().reset(seed=seed,options=options)
    def _activate(self,m):
        self.epoch[m]+=1
        super()._activate(m)
    def _refresh(self,m):
        super()._refresh(m)
        n=self.bays[m].node
        self.stage[m]=want(n,self.actions_available[m])
        t=time.perf_counter_ns();self.hp[m]=coded(n);self.posterior_ms+=(time.perf_counter_ns()-t)*1e-6
        self.prob[m]=1. if n.closed else 0. if n.cert else _probability(n)
    def _archive(self,m):
        self.stage[m]=-1
        super()._archive(m)
    def action_mask(self,i):
        # Policy supplies its visibility-limited order; capacity and execution gates live at the bay.
        mask=np.zeros((self.m,3),bool)
        if self.state[i]!=2: mask[:,self.capabilities[i].astype(bool)]=True
        return mask
    def _release(self,i):
        if self.state[i]==1:
            loc=self.start[i]+(self.time-self.departure[i])*self.velocity[i]
            self.cnt['travel_m']+=abs(loc-self.dep_pos[i]).sum()
            if self.kind[i] in ('det','hedge','conditional'):
                self.cnt[self.kind[i]+'_miss']+=1
        self.kind[i]=''
        super()._release(i)
    def order(self,i,m,k,kind):
        self.dep_pos[i]=self.start[i]+(self.time-self.departure[i])*self.velocity[i] if self.state[i]!=1 else self.dep_pos[i]
        if self.state[i]==1:
            self._release(i)
            self.counts['revisions']+=1
            self.counts['wasted_assignments']+=1
        self.dep_pos[i]=self.start[i].copy()
        EventEnv._dispatch(self,{i:(m,k)})
        assert self.state[i]==1 and self.target[i]==m
        self.kind[i]=kind
        self.cnt[kind+'_depart']+=1
    def cancel(self,i):
        self._release(i)
        self.counts['wasted_assignments']+=1
        self.counts['revisions']+=1
    def _arrive(self,i):
        m,k=self.target[i],self.skill[i]
        tag=self.kind[i]
        if tag in ('det','hedge','conditional') and self.lock[m]>=0:
            # Keep the reservation while remaining physically stationary.
            self.start[i]=self.bay_xy[m];self.velocity[i]=0.
            self.departure[i]=self.time
            self.eta[i]=self.turn_eta[i]=np.inf
            return
        if self.stage[m]!=k or self.lock[m]>=0:
            self._release(i);self.counts['wasted_assignments']+=1
            return
        if tag in ('det','hedge','conditional'):self.cnt[tag+'_hit']+=1
        self.cnt['travel_m']+=abs(self.bay_xy[m]-self.dep_pos[i]).sum()
        assert k!=2 or self.bays[m].node.cert
        assert k!=1 or self.bays[m].node.closed
        EventEnv._arrive(self,i)
        assert self.state[i]==2
        self.kind[i]='service'
    def _finish_service(self,i):
        m,k=int(self.target[i]),int(self.skill[i])
        idx=len(self.events)
        r=super()._finish_service(i)
        info=next(e[4] for e in self.events[idx:] if e[1]=='service_end')
        if k==1 and info.get('contact'):self.epoch[m]+=1
        return r
    def advance(self,cutoff):
        self.time=min(self.horizon,float(cutoff))
        while self.arrivals and self.arrivals[0][0]<=self.time:
            _,m=heapq.heappop(self.arrivals);self._activate(m)
        for i in np.flatnonzero(self.turn_eta<=self.time):
            self.start[i]=self.turn_xy[i];self.departure[i]=self.time
            self.velocity[i]=self.after_turn[i];self.turn_eta[i]=np.inf
        for i in np.flatnonzero((self.state==2)&(self.eta<=self.time)): self._finish_service(i)
        for i in np.flatnonzero((self.state==1)&(self.eta<=self.time)): self._arrive(i)
    def end(self):
        return self.time>=self.horizon or self.mode=='batch' and len(self.records)==self.m
    def extra(self):
        d=self.cnt.copy()
        d['travel_m']+=sum(abs(self.positions()[i]-self.dep_pos[i]).sum() for i in np.flatnonzero(self.state==1))
        for tag in ('det','hedge','conditional'):
            for suffix in ('depart','hit','miss'):d.setdefault(tag+'_'+suffix,0)
            d[tag+'_unresolved']=self.kind.count(tag)
            assert d[tag+'_depart']==d[tag+'_hit']+d[tag+'_miss']+d[tag+'_unresolved'],(tag,d)
        return d

def exact(env,v,eligible,cols):
    if not len(eligible) or not len(cols):return []
    # Unavailable edges and dummy columns allow partial matching without filling invalid tasks.
    tic=time.perf_counter_ns()
    n=len(eligible); q=len(cols)
    valid=np.isfinite(v)
    # Cardinality first; the bonus dominates the full feasible score spread.
    K=(1+2*np.max(np.abs(v[valid]),initial=0))*n+1
    mat=np.zeros((n,q+n));mat[:,:q]=np.where(valid,K+v,-K)
    ii,jj=linear_sum_assignment(mat,maximize=True)
    env.match_times.append((time.perf_counter_ns()-tic)*1e-6)
    return [(int(eligible[i]),int(cols[j])) for i,j in zip(ii,jj) if j<q and valid[i,j]]

def schedule(env,p,method):
    for i,tag in enumerate(env.kind):
        if tag not in ('det','hedge','conditional'):continue
        m,k=env.target[i],env.skill[i]
        if env.lock[m]<0:
            if env.stage[m]!=k:env.cancel(i)
            elif not np.isfinite(env.eta[i]):env._arrive(i)
    pos=env.positions()
    eta=np.abs(pos[:,None,:]-env.bay_xy[None,:,:]).sum(2)/env.speeds[:,None]
    stages=env.stage
    # Active reservations can be exchanged in one solve. Their owner always has a stay edge.
    eligible=np.array([i for i in range(env.n) if env.state[i]==0 or env.kind[i]=='primary'],int)
    free=(stages>=0)&(env.lock<0)
    for i in range(env.n):
        if env.kind[i] in ('det','hedge','conditional'):free[env.target[i]]=False
    cols=np.flatnonzero(free)
    if len(cols) and len(eligible):
        k=stages[cols];trip=eta[np.ix_(eligible,cols)]
        cap=env.capabilities[eligible]
        demand=np.bincount(k,minlength=3)/np.maximum(1,env.capabilities.sum(0))
        opportunity=(cap*demand).sum(1)[:,None]-demand[k]
        # Expected residual service uses public ambiguous-bay P(close), identical for every robot.
        residual=np.choose(k,[1.6+3.+4.*env.prob[cols],7.,3.])
        slack=env.horizon-env.time-trip-residual
        priority=p['stage']*(k+.5*(1.-np.clip(slack/env.horizon,0.,1.))*k)
        vals=priority-p['travel']*trip-p['shadow']*opportunity-2.*np.maximum(-slack,0)
        for a,i in enumerate(eligible):
            if env.state[i]==1:vals[a,cols==env.target[i]]+=1.5
        potential = getattr(env,'edge_potential',None)
        if potential is not None:
            vals += potential(env,eligible,cols,k,trip,demand)
        vals[~cap[:,k].astype(bool)]=-np.inf
        choices=exact(env,vals,eligible,cols)
        owners={i:m for i,m in choices}
        # Cancel released incumbents before accepting their replacement.
        for i in eligible:
            if env.state[i]==1 and (i not in owners or owners[i]!=env.target[i]):env.cancel(i)
        for i,m in choices:
            if env.state[i]==0:env.order(i,m,int(stages[m]),'primary')
    if method=='GlobalMatch':return
    for phase in ('det','conditional','hedge'):
        if phase=='hedge' and method!='PipeMatch':continue
        if phase=='conditional' and method!='DetPipe+Conditional':continue
        free=np.flatnonzero(env.state==0)
        if not len(free):break
        offers=[]
        for m in np.flatnonzero(env.lock>=0):
            j=env.lock[m];prev=env.skill[j];r=env.eta[j]-env.time
            if r<=0 or r>4.+1e-9:continue
            if phase=='det':
                target=0 if prev==1 else 2 if prev==0 and stages[m]==2 else -1
            elif phase=='conditional':
                target=2 if prev==1 else -1
            else:
                target=-1
                if prev==0 and stages[m]==0:
                    if env.hp[m]>=p['threshold']:target=1
                    if 1-env.hp[m]>=p['threshold']:target=2
            if target<0 or env.intentions[m,target]>0:continue
            offers.append((m,target,r))
        if not offers:continue
        ms,ks,rs=map(np.array,zip(*offers));ks=ks.astype(int)
        trip=eta[np.ix_(free,ms)]
        valid=(env.capabilities[free][:,ks]>0)&(trip>=rs-p['wait'])&(trip>.05)&(env.time+np.maximum(rs,trip)+DUR[ks]<=env.horizon)
        score=np.minimum(trip,rs)/(1.+trip)
        for i,m in exact(env,np.where(valid,score,-np.inf),free,ms):
            k=int(ks[np.flatnonzero(ms==m)[0]])
            env.order(i,m,k,phase)
def pipe_roll(sc,ep,method,p,split='test',n=9,m=18):
    env=Engine(sc,split,n,m)
    env.reset(seed=ep)
    while not env.end():
        t=time.perf_counter_ns();schedule(env,p,method)
        env.times.append((time.perf_counter_ns()-t)*1e-6)
        env.advance(min(env._next_event(),env.horizon))
    env.decisions=len(env.times);env.compute_seconds=sum(env.times)*.001
    return dict(**row(env,sc,ep,method),**env.extra(),posterior_amortized_ms=env.posterior_ms/max(1,env.decisions),compute_with_posterior_ms=(sum(env.times)+env.posterior_ms)/max(1,env.decisions),decision_p95_ms=np.percentile(env.times,95),match_avg_ms=np.mean(env.match_times) if env.match_times else 0, match_p95_ms=np.percentile(env.match_times,95) if env.match_times else 0)
