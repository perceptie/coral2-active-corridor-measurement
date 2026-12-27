"""Addressed radio packets. Only Mirror and the ego's odometry enter propose()."""
from collections import defaultdict, Counter
from dataclasses import dataclass
import heapq,time
import numpy as np
from .core import row
from .pipe import Engine,DUR
from .assignment import linear_sum_assignment

POINTS=[(0.,0.),(1.5,0.),(3.,0.),(3.,.15),(5.,.30)]
PROTOCOLS=['Naive-Async','Global-Replan-Async','Lease-Frontier-CORAL']
@dataclass(frozen=True)
class Intent:
    t:float; seq:int; holder:int; bay:int; skill:int; state:int; epoch:int; end:float; expiry:float; x:float; y:float; tag:str
@dataclass(frozen=True)
class Belief:
    t:float; seq:int; bay:int; epoch:int; stage:int; prob:float; hp:float; holder:int; expiry:float
class Mirror:
    def __init__(self,m,n,xy):
        self.epoch=np.zeros(m,int);self.seq=np.full(m,-1,int);self.k=np.full(m,-1,int);self.p=np.zeros(m)
        self.occupied_until=np.full(m,-np.inf);self.hp=np.full(m,.5)
        self.peers=[Intent(0.,-1,i,-1,-1,0,0,0.,0.,*xy[i],'') for i in range(n)]
    def ingest(self,msg):
        if isinstance(msg,Belief):
            m=msg.bay
            if (msg.epoch,msg.seq)<=(self.epoch[m],self.seq[m]):return False
            self.epoch[m],self.seq[m],self.k[m],self.p[m],self.hp[m]=msg.epoch,msg.seq,msg.stage,msg.prob,msg.hp
        else:
            if msg.seq<=self.peers[msg.holder].seq:return False
            self.peers[msg.holder]=msg
        return True

def propose(v,i,now,xy,state,old,oldk,issued,tag,sites,cap,speed,horizon,p,protocol,changed,front,audit=None):
    """Public geometry, clock and capability roster; peer positions come from announced records."""
    if state==2:return None
    lease=protocol==PROTOCOLS[2]
    current=v.peers[i]
    own_live=state==1 and v.epoch[old]==issued and (v.k[old]==oldk or (tag!='primary' and v.k[old]>=0))
    # A belief outside the fixed bay neighborhood cannot revoke a valid own lease.
    if lease and own_live and old not in changed and not any(front[m,i] for m in changed if m>=0):return None
    free=np.flatnonzero(v.k>=0)
    busy={}
    for a in v.peers:
        if a.holder==i or a.bay<0 or a.epoch!=v.epoch[a.bay] or (a.expiry if lease else a.end + (DUR[a.skill] if a.state==1 else 0))<=now:continue
        busy.setdefault(a.bay,[]).append(a)
    def wins(a):
        return a.state==2 or (a.end,a.holder)<(current.end,i)
    blocked=own_live and any(wins(a) and a.skill==oldk for a in busy.get(old,[]))
    if lease and blocked:own_live=False
    # Common scheduler: match ego and locally idle teammates, using latest advertised positions.
    eligible=[i]; positions=[xy]
    for a in v.peers:
        if a.holder==i or (a.state and (a.expiry if lease else a.end + (DUR[a.skill] if a.state==1 else 0))>now):continue
        eligible.append(a.holder)
        positions.append(sites[a.bay] if a.bay>=0 else (a.x,a.y))
    idx=np.array(eligible);coords=np.asarray(positions)
    travel=np.abs(coords[:,None]-sites[free]).sum(2)/speed[idx,None]
    k=v.k[free]; d=np.bincount(k,minlength=3)/np.maximum(1,cap.sum(0))
    residual=np.choose(k,[4.6+4*v.p[free],7.,3.])
    slack=horizon-now-travel-residual
    values=p['stage']*(k+.5*(1-np.clip(slack/horizon,0.,1.))*k)-p['travel']*travel-p['shadow']*((cap[idx]*d).sum(1)[:,None]-d[k])-2*np.maximum(-slack,0)
    valid=cap[idx][:,k]>0
    valid[0,v.occupied_until[free]>now]=False
    for j,m in enumerate(free):
        for a in busy.get(m,[]):
            if a.state==2 or a.skill==k[j]:
                valid[:,j]=False
                if state==1 and m==old and oldk==k[j] and not wins(a):valid[0,j]=True
                break
    valid[0,v.occupied_until[free]>now]=False
    if state==1 and own_live and oldk==v.k[old]:
        values[0,free==old]+=1.5
    if lease and own_live:
        relevant=np.array([m==old or m in changed and front[m,i] for m in free],bool)
        valid[0]&=relevant
    goal=None
    if valid.shape[1] and valid[0].any():
        K=(2*np.abs(values[valid]).max()+1)*len(idx)+1
        matrix=np.zeros((len(idx),len(free)+len(idx)))
        matrix[:,:len(free)]=np.where(valid,K+values,-K)
        _,cols=linear_sum_assignment(matrix)
        j=cols[0]
        if j<len(free) and valid[0,j]:
            m=free[j]
            if lease and own_live and m!=old:
                old_eta=abs(xy-sites[old]).sum()/speed[i]
                oldval=p['stage']*oldk-p['travel']*old_eta
                if values[0,j]<=oldval+p['repair']:return None
            # Record only accepted moves from a still-valid commitment.
            # The original eligibility, improvement test and command remain unchanged.
            if audit is not None and own_live and not blocked and m!=old:
                if lease and current.expiry<now:
                    audit.append('expired')
                else:
                    audit.append('opportunity')
            goal=(int(m),int(k[j]),int(v.epoch[m]),'primary')
    if state==1 and goal is None and own_live:return None
    if goal is None and state==0:
        picks=[]
        for m,active in busy.items():
            for a in active:
                if a.state!=2 or not 0<a.end-now<=4.+1e-8:continue
                skill=-1;kind='det'
                if a.skill==1:skill=0
                elif a.skill==0 and v.k[m]==2:skill=2
                elif a.skill==0 and v.k[m]==0:
                    kind='hedge'
                    if v.hp[m]>=p['threshold']:skill=1
                    if 1-v.hp[m]>=p['threshold']:skill=2
                if skill<0 or not cap[i,skill] or any(b.skill==skill for b in active):continue
                trip=abs(xy-sites[m]).sum()/speed[i]
                if trip>.05 and trip>=a.end-now-p['wait'] and now+max(trip,a.end-now)+DUR[skill]<=horizon:
                    picks.append((kind!='det',-min(trip,a.end-now)/(1+trip),m,skill,kind))
        if picks:
            _,_,m,k,kind=min(picks)
            goal=(m,k,int(v.epoch[m]),kind)
    if state==1 and goal and goal[:3]==(old,oldk,issued):return None
    if state==1 and goal is None and not own_live:return (-1,-1,-1,'cancel')
    return goal

class Radio(Engine):
    def __init__(self,sc,split,n,m,proto,delay,drop,p):
        super().__init__(sc,split,n,m)
        self.proto,self.delay,self.drop,self.p=proto,delay,drop,p
    def reset(self,*,seed,options=None):
        self.queue=[];self.seq=0;self.net=Counter()
        self.rng_net=np.random.default_rng([seed,906417])
        self.v=[Mirror(self.m,self.n,self.depots) for _ in range(self.n)]
        self.ver=np.zeros(self.m,int)
        self.issued=np.full(self.n,-1,int)
        self.in_stale=np.zeros(self.n,bool)
        self.dirty=defaultdict(list)
        self.blast=defaultdict(set);self.belief_ids=set();self.delivered_ids=set()
        self.source_msg={};self.belief_cache={}
        self.direct=defaultdict(set)
        self.singlehop=defaultdict(set)
        self.eligible_swaps=defaultdict(set)
        self.revision_triggers=Counter()
        self.wake_at=np.full(self.n,np.inf)
        self.last_tx=np.full(self.n,-np.inf);self.pending_tx={}
        from collections import deque
        self.inbox=deque()
        self.local_ms=[];self.batch_ms=[]
        self.front=np.zeros((self.m,self.n),bool)
        for m,xy in enumerate(self.bay_xy):
            # Six equidistant depot specialists may share a row; deterministic rotating tie order.
            order=sorted(range(self.n),key=lambda i:(abs(self.depots[i]-xy).sum(),(i-m)%self.n))
            self.front[m,order[:min(3,self.n)]]=True
        return super().reset(seed=seed,options=options)
    def _archive(self,m):
        # Teammates in transit receive the terminal fact only when delivered or on site.
        self.records.append(dict(self.bays[m].diagnostics(),bay=m,arrival=self.birth[m],end=self.time,first_service=self.first_service[m]))
        self.bays[m]=None;self.features[m,10]=0;self.actions_available[m]=self.demand[m]=False
        self.stage[m]=-1;self.survival[m]=0; self.public_outcomes[m]=0
        if self.mode=='dynamic':
            self.rng.uniform(1.,6.)
            self.arrivals=[(t,j) for t,j in self.arrivals if j!=m]
            rng=np.random.default_rng([self.episode_seed,m,int(self.generation[m]),8123])
            self.arrivals.append((self.time+rng.uniform(1.,6.),m));heapq.heapify(self.arrivals)
    def delivery(self,i,msg,cause):
        if isinstance(msg,Intent) and msg.holder==i:
            self.v[i].ingest(msg)
            if msg.state==0:self.inbox.append((i,None,cause))
        else:self.inbox.append((i,msg,cause))
    def emit(self,msg,source,local,cause):
        # Each destination gets a separately drawn erasure. Local co-located observations bypass radio.
        ids=[];draw=self.rng_net.random(self.n)
        for i in range(self.n):
            if i in local:
                self.delivery(i,msg,cause)
            elif i!=source:
                self.net['sent']+=1
                if draw[i]<self.drop:self.net['dropped']+=1
                else:ids.append(i)
        if ids:heapq.heappush(self.queue,(self.time+self.delay,msg.seq,ids,msg,cause))
    def broadcast_belief(self,m,source):
        self.seq+=1
        j=int(self.lock[m]); end=self.eta[j] if j>=0 else self.time
        msg=Belief(self.time,self.seq,m,int(self.epoch[m]),int(self.stage[m]),float(self.prob[m]),float(self.hp[m]),j,float(end))
        self.belief_cache[m]=msg
        self.belief_ids.add(msg.seq)
        self.source_msg[msg.seq]=msg
        at=np.flatnonzero(np.abs(self.positions()-self.bay_xy[m]).sum(1)<1e-8)
        self.emit(msg,source,set(at)|({source} if source>=0 else set()),msg.seq)
    def intent(self,i,cause=None):
        self.seq+=1
        state=int(self.state[i]);m=int(self.target[i]);xy=self.start[i]+(self.time-self.departure[i])*self.velocity[i]
        end=(self.eta[i] if np.isfinite(self.eta[i]) else self.time+4.) if state else self.time
        # Movement lease covers the advertised service; a finite guard interval accommodates jitter.
        expiry=(end+self.p.get('ttl_service',1.)*(DUR[self.skill[i]] if state==1 else 0)
                +self.p.get('ttl_guard',.5)) if state else self.time
        msg=Intent(self.time,self.seq,i,m,int(self.skill[i]),state,int(self.issued[i]),end,expiry,*xy,self.kind[i])
        self.delivery(i,msg,cause)
        if self.time>=self.last_tx[i]+.1-1e-10:
            self.publish_intent(i,msg,cause)
        else:
            self.pending_tx[i]=(msg,cause)
            self.wake_at[i]=self.last_tx[i]+.1
    def publish_intent(self,i,msg,cause):
        self.last_tx[i]=self.time;self.wake_at[i]=np.inf
        self.pending_tx.pop(i,None)
        self.emit(msg,i,set(),cause)
    def _activate(self,m):
        super()._activate(m)
        self.broadcast_belief(m,-1)
    def _finish_service(self,i):
        m,k=self.target[i],self.skill[i];idx=len(self.events)
        stale=self.in_stale[i];self.in_stale[i]=False
        val=super()._finish_service(i)
        info=next(e[4] for e in self.events[idx:] if e[1]=='service_end')
        bad=(info.get('collision_energy',0)>0 or info.get('reason') in ('approach_collision','withdrawal_collision') or
             (self.records and self.records[-1].get('end')==self.time and self.records[-1].get('bay')==m and self.records[-1]['status'] in ('unstable_contact','target_tipped')))
        if k in (1,2) and bad:self.net['all_collision']+=1
        if stale and (info.get('collision_energy',0)>0 or info.get('reason') in ('approach_collision','withdrawal_collision') or (self.records and self.records[-1].get('end')==self.time and self.records[-1].get('bay')==m and self.records[-1]['status'] in ('unstable_contact','target_tipped'))):
            self.net['stale_collision']+=1
        self.broadcast_belief(int(m),int(i));self.intent(int(i),self.seq)
        return val
    def _arrive(self,i):
        m,k=int(self.target[i]),int(self.skill[i])
        msg=self.belief_cache.get(m)
        if self.lock[m]>=0:self.v[i].occupied_until[m]=self.eta[self.lock[m]]
        tag=self.kind[i];cause=msg.seq if msg else None
        if msg:self.delivery(i,msg,cause)
        self.net['arrivals']+=1
        if self.lock[m]>=0 and tag in ('det','hedge') and self.skill[self.lock[m]]!=k:
            self.start[i]=self.bay_xy[m];self.departure[i]=self.time;self.velocity[i]=0.
            self.eta[i]=self.turn_eta[i]=np.inf
            return
        if self.bays[m] is None or self.lock[m]>=0:
            self.net['duplicate']+=1;self._release(i);self.counts['wasted_assignments']+=1
            # Local perception of occupancy supplies the active robot's actual *public* service intent.
            j=self.lock[m]
            if j>=0:self.delivery(i,self.v[j].peers[j],cause)
            self.intent(i,cause);return
        stale=self.issued[i]!=self.epoch[m]
        if k in (1,2):self.net['actuator_arrivals']+=1
        if self.proto==PROTOCOLS[-1]:
            own=self.v[i].peers[i]
            competing=any(a.holder!=i and a.bay==m and a.skill==k and a.epoch==self.issued[i] and a.expiry>self.time and (a.end,a.holder)<(own.end,i) for a in self.v[i].peers)
            if own.expiry<self.time or competing:
                self.net['lease_aborts']+=1
                self._release(i);self.counts['wasted_assignments']+=1
                self.intent(i,cause);return
        if self.proto!=PROTOCOLS[0] or k==0:
            # Local reassessment after the scheduled clear may legitimately issue a fresh Observe.
            # Other pipelined commands require actual certification and a fresh local epoch.
            if tag in ('det','hedge') and self.stage[m]==k:
                self.issued[i]=self.epoch[m];stale=False
            if (stale and k in (1,2)) or self.stage[m]!=k:
                self.net['aborted_epoch']+=int(stale and k in (1,2))
                self.net['obsolete']+=1;self._release(i);self.counts['wasted_assignments']+=1
                self.intent(i,cause);return
        self.in_stale[i]=bool(stale and k in (1,2))
        if k in (1,2):
            self.net['physical_starts']+=1
            self.net['stale_executions']+=self.in_stale[i]
        if tag in ('det','hedge'):self.cnt[tag+'_hit']+=1
        self.cnt['travel_m']+=abs(self.bay_xy[m]-self.dep_pos[i]).sum()
        self.start[i]=self.bay_xy[m];self.departure[i]=self.time;self.velocity[i]=0.;self.turn_eta[i]=np.inf
        self.state[i]=2;self.lock[m]=i;self.eta[i]=self.time+DUR[k];self.kind[i]='service'
        if np.isnan(self.first_service[m]):self.first_service[m]=self.time
        self.events.append((self.time,'service_start',i,m,k))
        self.intent(i,cause)
    def cycle(self):
        for i in np.flatnonzero(self.wake_at<=self.time):
            if i in self.pending_tx:self.publish_intent(i,*self.pending_tx[i])
        while self.queue and self.queue[0][0]<=self.time:
            _,_,ids,msg,cause=heapq.heappop(self.queue)
            for i in ids:self.delivery(i,msg,cause)
        for i in np.flatnonzero((self.state==1)&~np.isfinite(self.eta)):
            if self.lock[self.target[i]]<0:self._arrive(i)
        if not self.inbox:return
        begin=time.perf_counter_ns()
        interrupts=0
        while self.inbox:
            interrupts+=1
            if interrupts>20000:raise RuntimeError(("inbox loop",self.time,self.proto,self.state.tolist(),list(self.inbox)[:2]))
            i,msg,cause=self.inbox.popleft()
            if msg is not None:
                if not self.v[i].ingest(msg):continue
                if isinstance(msg,Belief):self.delivered_ids.add(msg.seq)
            if self.state[i]==2:continue
            changed={msg.bay} if msg is not None and msg.bay>=0 else set()
            xy=self.start[i]+(self.time-self.departure[i])*self.velocity[i]
            audit=[]
            t=time.perf_counter_ns()
            proposal=propose(self.v[i],i,self.time,xy,self.state[i],self.target[i],self.skill[i],self.issued[i],self.kind[i],
                            self.bay_xy,self.capabilities,self.speeds,self.horizon,self.p,self.proto,changed,self.front,audit)
            self.local_ms.append((time.perf_counter_ns()-t)*1e-6)
            if proposal is None:continue
            m,k,v,tag=proposal
            if self.state[i]==1:
                assert cause in self.belief_ids
                self.blast[cause].add(i)
                if isinstance(msg,Belief):
                    assert cause==msg.seq
                    self.singlehop[cause].add(i)
                    if audit==['opportunity']:
                        self.eligible_swaps[cause].add(i)
                        if self.proto==PROTOCOLS[-1]:
                            # Fail on an out-of-neighborhood decision before counting;
                            # do not truncate or project lease decisions onto the cap.
                            assert m==msg.bay and self.front[msg.bay,i]
                            self.direct[cause].add(i)
                        elif m==msg.bay and self.front[msg.bay,i]:
                            # Ungated controls: report both the comparable subset
                            # and all one-hop swaps in the update log.
                            self.direct[cause].add(i)
                        self.revision_triggers['live_swap']+=1
                    elif audit==['expired']:
                        self.revision_triggers['expired']+=1
                    else:self.revision_triggers['other_one_hop']+=1
                elif msg is None:self.revision_triggers['local']+=1
                else:self.revision_triggers['intent']+=1
            if tag=='cancel':self.cancel(i)
            else:
                self.order(i,m,k,tag);self.issued[i]=v
            self.intent(i,cause)
        self.batch_ms.append((time.perf_counter_ns()-begin)*1e-6)
def radio_roll(sc,ep,proto,point,p,split='test',n=9,m=18,env_factory=Radio):
    env=env_factory(sc,split,n,m,proto,*point,p);env.reset(seed=ep)
    prev_clock=-1.; ties=0
    while not env.end():
        ties=ties+1 if env.time==prev_clock else 0; prev_clock=env.time
        if ties>80:raise RuntimeError(("zero-time event loop",env.time,env.proto,env.delay,env.state.tolist(),env.target.tolist(),env.kind,env.eta.tolist(),env.wake_at.tolist(),list(env.events[-8:])))
        env.cycle()
        deadline=min(env._next_event(),env.horizon,env.queue[0][0] if env.queue else np.inf,env.wake_at.min())
        env.advance(deadline)
    env.decisions=len(env.local_ms);env.compute_seconds=sum(env.local_ms)*.001
    details=env.records+[b.diagnostics() for b in env.bays if b is not None]
    vs=[r for r in details if r['regime']=='V']
    accounting=dict(all_collision=env.net['all_collision'],v_count=len(vs),v_false=sum(bool(r['ever_closed']) for r in vs),
                    wasted_bits=int(env.waste_bits+env.counts['wasted_assignments']),dispatched_bits=int(env.dispatched_bits))
    net={s:env.net[s] for s in ['sent','dropped','arrivals','duplicate','obsolete','physical_starts','stale_executions','stale_collision','aborted_epoch','actuator_arrivals','lease_aborts']}
    if proto!=PROTOCOLS[0]:assert net['stale_executions']==0
    radii=[len(env.blast[b])/env.n for b in env.belief_ids]
    return dict(**row(env,sc,ep,proto),**env.extra(),**net,**accounting,posterior_amortized_ms=env.posterior_ms/max(1,env.decisions),compute_with_posterior_ms=(sum(env.local_ms)+env.posterior_ms)/max(1,env.decisions),delay=point[0],drop=point[1],net_updates=len(radii),wasted_trips=env.counts['wasted_assignments'],
                blast_sum=sum(radii),blast=max(radii,default=0),blast_mean=float(np.mean(radii)),local_p95_ms=np.percentile(env.local_ms,95) if env.local_ms else 0,
                batch_mean_ms=np.mean(env.batch_ms) if env.batch_ms else 0,batch_p95_ms=np.percentile(env.batch_ms,95) if env.batch_ms else 0)
