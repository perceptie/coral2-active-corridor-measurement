import json, time
import numpy as np
from marl.env_wrapper import EventEnv, RULE
from fleet_core.calibrate import slot_key,predictors
from fleet_core.physical import Slot,ROOT
from functools import lru_cache
from dataclasses import dataclass

@dataclass(frozen=True)
class Setting:
    stop: bool=False
    camera: bool=False
    hedge: bool=False

SETS={'Shadow':Setting(),'Stop':Setting(True),'Fleet':Setting(True,True),
      'LocalHedge':Setting(True,False,True),'Full':Setting(True,True,True),
      'Pilot':Setting(True,True,True),'Rule':Setting()}

FLEETS={'Clearer-Bottleneck':[(1,0,0)]*4+[(0,1,0)]+[(0,0,1)]*4,
        'Scout-Bottleneck':[(1,0,0)]+[(0,1,0)]*4+[(0,0,1)]*4,
        'Picker-Bottleneck':[(1,0,0)]*4+[(0,1,0)]*4+[(0,0,1)],
        'Skewed-MA':[(1,0,1)]+[(1,0,0)]*6+[(0,1,1)]*2}
@lru_cache(maxsize=1)
def coeff():
    return np.array(json.loads((ROOT/'calibration.json').read_text())['coef'])

class FleetEnv(EventEnv):
    def __init__(self,team,mix,mode,method,split,params):
        super().__init__(RULE,n=9,m=18,team=team if team not in FLEETS else 'SA-Het',
                         mix=mix,mode=mode,split=split,horizon=120. if mode=='dynamic' else 90.)
        if team in FLEETS:
            self.capabilities[:]=FLEETS[team]
        self.setting=SETS[method]
        self.strategy=method
        self.params=params

    def reset(self,*,seed,options=None):
        self.spec=np.zeros(9,bool)
        self.depart_xy=np.zeros((9,2))
        self.motion=np.zeros(9,bool)
        self.trips=self.hits=self.misses=self.unsafe=0
        self.distance=self.hedge_distance=self.miss_distance=0.
        self.view_changes=self.view_calls=self.early_services=0
        self.service_view_ms=0.
        self.pc=np.zeros(18)
        self.early=np.zeros(18,bool)
        self.raw_av=np.zeros((18,3),bool)
        self.legit=np.zeros((18,2),bool)
        self.block_hint=np.zeros(18,bool)
        self.prices=np.ones(3)
        self.ban=set()
        return super().reset(seed=seed,options=options)

    def _activate(self,m):
        key=slot_key(self.split,self.episode_seed,m,int(self.generation[m]),self.mix)
        self.generation[m]+=1
        self.bays[m]=Slot(self.cfg,key)
        self.birth[m]=self.time
        self.first_service[m]=np.nan
        self._refresh(m)
        self.counts['arrived']+=1
        self.events.append((self.time,'arrival',m))

    def _refresh(self,m):
        super()._refresh(m)
        self.raw_av[m]=self.actions_available[m]
        n=self.bays[m].node
        self.legit[m]=[n.closed,n.cert]
        self.pc[m]=1. if n.closed else 0. if n.cert else 1./(1.+np.exp(-np.dot(predictors(n),coeff())))
        self.block_hint[m]=n.seen_blocker and n.raw[1]
        self.early[m]=False

    def _archive(self,m):
        super()._archive(m)
        self.raw_av[m]=False
        self.legit[m]=False
        self.early[m]=False

    def _travelled(self,i):
        xy=self.start[i]+(self.time-self.departure[i])*self.velocity[i]
        return float(np.abs(xy-self.depart_xy[i]).sum()) if self.motion[i] else 0.

    def _record_motion(self,i,miss=False):
        d=self._travelled(i)
        self.distance+=d
        if self.spec[i]:
            self.hedge_distance+=d
            if miss:
                self.miss_distance+=d
        self.motion[i]=False

    def _release(self,i):
        self._record_motion(i,miss=bool(self.spec[i]))
        if self.spec[i]:
            self.misses+=1
            self.spec[i]=False
        super()._release(i)

    def action_mask(self,i):
        mask=super().action_mask(i)
        if getattr(self,'_ordering_hedge',None)==i and self.state[i]==0:
            m,k=self._hedge_goal
            if self.capabilities[i,k] and not self.intentions[m,k]:
                mask[m,k]=True
        return mask

    def _dispatch(self,commands):
        # Apply ordinary service reservations before speculative travel.
        for i,cmd in sorted(commands.items(),key=lambda x:(len(x[1])>2,x[0])):
            m,k=cmd[:2]
            spec=len(cmd)>2
            self._ordering_hedge=i if spec else None
            self._hedge_goal=(m,k)
            xy=self.positions()[i].copy()
            count=self.counts['assignments']
            super()._dispatch({i:(m,k)})
            self._ordering_hedge=None
            if self.counts['assignments']>count:
                self.depart_xy[i]=xy
                self.motion[i]=True
                self.spec[i]=spec
                if spec:
                    self.trips+=1

    def _arrive(self,i):
        m,k=self.target[i],self.skill[i]
        if self.spec[i] and not (self.legit[m,k-1] and self.lock[m]<0 and self.raw_av[m,k]):
            # Park with a live reservation. No service clock runs.
            self.start[i]=self.bay_xy[m]
            self.departure[i]=self.time
            self.velocity[i]=0.
            self.eta[i]=self.turn_eta[i]=np.inf
            return
        if self.spec[i]:
            assert k in (1,2) and self.legit[m,k-1] and self.raw_av[m,k]
            self._record_motion(i)
            self.spec[i]=False
            self.hits+=1
        elif self.lock[m]<0 and self.actions_available[m,k]:
            self._record_motion(i)
        if k==1 and self.early[m] and self.lock[m]<0 and self.actions_available[m,k]:
            self.early_services+=1
        super()._arrive(i)

    def _finish_service(self,i):
        m,k=self.target[i],self.skill[i]
        bay=self.bays[m]
        start=time.perf_counter()
        if k==0:
            self.view_calls+=1
            bay.weights=None
            if self.setting.camera:
                delta=np.log((1+self.prices[1])/(1+self.prices[0]))
                w=np.exp(np.clip(self.params['warp']*delta,-2.,2.))
                bay.weights=np.array([1./w,w],dtype=np.float32)
            ref=int(bay.node.local.argmax())
            v=ref if bay.weights is None else int((bay.node.spectra@bay.weights+.2*bay.node.local).argmax())
            self.view_changes+=int(v!=ref)
            self.service_view_ms+=1000*(time.perf_counter()-start)
        return super()._finish_service(i)

    def repair(self):
        for i in np.flatnonzero(self.spec):
            m,k=self.target[i],self.skill[i]
            legal=self.legit[m,k-1] and self.raw_av[m,k]
            if legal and self.lock[m]<0 and np.isinf(self.eta[i]):
                self._arrive(i)
            elif not legal and (self.legit[m].any() or not self.intentions[m,0]):
                # A miss cannot be converted into early uncertified clearing.
                self.ban.add((int(i),int(m),int(self.generation[m])))
                self._release(i)
                self.counts['wasted_assignments']+=1
                self.counts['revisions']+=1
        self.next_event=self._next_event()

    def update_prices(self,eta):
        active=self.features[:,10]>0
        ambiguous=active & ~self.legit.any(1)
        demand=np.stack([ambiguous,active*self.pc,active],axis=1).astype(float)
        work=demand.sum(0)
        # Per-robot fractional capacity recovers continuously as remaining
        # travel/service time decays. Mean travel is demand-weighted by skill.
        remaining=np.where(self.state==0,0.,np.minimum(30.,np.maximum(0.,self.eta-self.time)))
        available=np.where(self.state==0,1.,1./(1.+remaining/6.))
        capacity=(self.capabilities*available[:,None]).sum(0)
        typical=(eta.T@self.capabilities)/np.maximum(1,self.capabilities.sum(0))
        travel=(typical*demand).sum(0)/np.maximum(1,work)
        self.prices=work*(np.array([1.6,4.,3.])+.35*travel)/(np.maximum(.4,capacity)*12.)
        self.early.fill(False)
        self.actions_available[:]=self.raw_av
        if self.setting.stop:
            cost_view=1.6*(1+self.prices[0])
            cost_clear=4.*(1+self.prices[1])
            self.early=ambiguous & self.block_hint & (self.pc>=self.params['min_p']) & (cost_view>(1-self.pc)*(cost_clear+self.params['risk'])) & (self.intentions[:,0]==0)
            self.actions_available[self.early,0]=False
            self.actions_available[self.early,1]=True

    def extras(self):
        unresolved=int(self.spec.sum())
        assert self.trips==self.hits+self.misses+unresolved
        in_flight=[self._travelled(i) for i in range(self.n)]
        return dict(hedges=self.trips,hedge_hits=self.hits,hedge_misses=self.misses,hedge_unresolved=unresolved,
            travel_m=self.distance+sum(in_flight),hedge_m=self.hedge_distance+np.dot(in_flight,self.spec),
            failed_hedge_m=self.miss_distance,view_calls=self.view_calls,changed_views=self.view_changes,
            early_services=self.early_services,unsafe_hedge_services=self.unsafe,
            incremental_view_select_ms=self.service_view_ms)

def schedule(env,policy=None):
    env.repair()
    xy=env.positions()
    eta=abs(xy[:,None]-env.bay_xy[None]).sum(-1)/env.speeds[:,None]
    env.update_prices(eta)
    p=env.prices
    bonus=np.array([2.,3.,5.])*(1+.28*np.log1p(p))
    age=.5*(env.time-env.birth)/env.horizon
    pref=bonus[None,:]+age[:,None]
    # Max-price alternative skill is the opportunity cost of using a flexible robot.
    alternatives=np.stack([(env.capabilities*p[None,:]*np.array([j!=k for j in range(3)])).max(1) for k in range(3)],axis=1)
    preserve=1./(1.+env.params['preserve']*alternatives/(1.+p[None,:]))
    gains=np.ones((env.n,5)) if policy is None else policy(env,eta)
    options=[]
    for i in range(env.n):
        if env.state[i]==2 or env.spec[i]:
            continue
        mask=env.action_mask(i)
        # A single currently wanted service per slot, as in the rule baseline.
        wanted=np.where(env.legit[:,1],2,np.where(env.legit[:,0]|env.early|~env.raw_av[:,0],1,0))
        ms=np.flatnonzero(mask[np.arange(env.m),wanted])
        for m in ms:
            k=int(wanted[m])
            if k==1 and not env.legit[m,0] and (i,int(m),int(env.generation[m])) in env.ban:
                continue
            lateness=max(0.,env.time+eta[i,m]+(1.6,4.,3.)[k]-env.horizon)
            val=pref[m,k]*preserve[i,k]*gains[i,k]/(1.+eta[i,m]*gains[i,3]+3.*lateness)
            if env.state[i]==1:
                om,ok=env.target[i],env.skill[i]
                old=pref[om,ok]*preserve[i,ok]*gains[i,ok]/(1+max(0.,env.eta[i]-env.time))
                if val<1.55*old+.12:
                    continue
            options.append((-val,i,int(m),k))
    cmd={}
    used=set()
    for _,i,m,k in sorted(options):
        if i not in cmd and m not in used:
            cmd[i]=(m,k)
            used.add(m)
    if not env.setting.hedge:
        return cmd
    scouts=(env.intentions[:,0]>0).copy()
    for i,(m,k) in cmd.items():
        if env.state[i]==1 and env.skill[i]==0:
            scouts[env.target[i]]=False
        if k==0:
            scouts[m]=True
    choices=[]
    for m in np.flatnonzero(scouts & ~env.legit.any(1) & ~env.early &
                            (env.features[:,10]>0) & (env.intentions[:,1:].sum(1)==0)):
        for k,prob in ((1,env.pc[m]),(2,1-env.pc[m])):
            threshold=np.clip(env.params['hedge']+.12*np.tanh(np.log((1+p[k])/(1+p[0]))),.15,.90)
            for i in np.flatnonzero((env.state==0)&(env.capabilities[:,k]>0)):
                if i in cmd or prob<threshold/gains[i,4] or eta[i,m]<.1 or env.time+eta[i,m]+(4.,3.)[k-1]>env.horizon:
                    continue
                score=prob*preserve[i,k]*gains[i,k]/(2+eta[i,m])
                choices.append((-score,int(i),int(m),k))
    hedged=set()
    for _,i,m,k in sorted(choices):
        if i not in cmd and m not in hedged:
            cmd[i]=(m,k,'hedge')
            hedged.add(m)
    return cmd
