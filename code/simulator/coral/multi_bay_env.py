"""Continuous travel, event-timed service and simultaneous decentralized dispatch.

step accepts {robot_id: (bay_id, skill)}. Skills are observe, clear, grasp
(or indices 0, 1, 2). Missing commands preserve intentions. A None command
withdraws a travelling robot. The default observation is shared team state.
"""
from collections import Counter
import heapq
import numpy as np

from .config import SimConfig
from .single_bay_env import SingleBayEnv,ACTIONS

class MultiBayHeteroEnv:
    def __init__(self,n_robots=6,n_bays=12,config=SimConfig(),*,team="SA-Het",
                 mode="batch",horizon=120.,dt=.5,length=12.,mix=(.25,.35,.40),
                 capabilities=None,speeds=None,revision=True,safe_masks=True,layout="aisles"):
        if mode not in ("batch","dynamic") or team not in ("SA-Het","MA-Het"):
            raise ValueError("invalid environment mode/team")
        if min(n_robots,n_bays,length,horizon,dt)<=0:
            raise ValueError("positive dimensions and times required")
        self.n,self.m = int(n_robots),int(n_bays)
        self.cfg,self.mode,self.horizon,self.dt = config,mode,horizon,dt
        if layout not in ("aisles","workcell"):
            raise ValueError("invalid floor layout")
        self.layout = layout
        self.revision,self.safe_masks = revision,safe_masks
        self.mix = np.asarray(mix,float)
        modes = [(1,0,0),(0,1,0),(0,0,1)] if team=="SA-Het" else [(1,0,1),(1,0,0),(0,1,1)]
        self.capabilities = np.asarray(capabilities if capabilities is not None else
                                       [modes[i%3] for i in range(self.n)],int)
        self.speeds = np.asarray(speeds if speeds is not None else
                                 [(.95,.72,.82)[i%3] for i in range(self.n)],float)
        if (self.capabilities.shape!=(self.n,3) or self.speeds.shape!=(self.n,) or
                not np.isin(self.capabilities,[0,1]).all() or np.any(self.speeds<=0)):
            raise ValueError("invalid team")
        columns = int(np.ceil(np.sqrt(self.m)))
        rows = int(np.ceil(self.m/columns))
        self.bay_xy = np.array([((i%columns+1)*length/(columns+1),
                                 (i//columns+1)*length/(rows+1)) for i in range(self.m)])
        self.depots = np.array([(0.,(i%3+1)*length/4) for i in range(self.n)])

    def reset(self,*,seed=None,options=None):
        self.rng = np.random.default_rng(seed)
        self.time = 0.
        self._snapshot = None
        self.bays = [None]*self.m
        self.state = np.zeros(self.n,np.int8)  # idle/travel/service
        self.target = np.full(self.n,-1,int)
        self.skill = np.full(self.n,-1,int)
        self.eta = np.full(self.n,np.inf)
        self.turn_eta = np.full(self.n,np.inf)
        self.turn_xy = np.zeros((self.n,2))
        self.after_turn = np.zeros((self.n,2))
        self.start = self.depots.copy()
        self.velocity = np.zeros_like(self.start)
        self.departure = np.zeros(self.n)
        self.lock = np.full(self.m,-1,int)
        self.features = np.zeros((self.m,12),np.float32)
        self.demand = np.zeros((self.m,3),bool)
        self.actions_available = np.zeros((self.m,3),bool)
        self.intentions = np.zeros((self.m,3),int)
        self.birth = np.zeros(self.m)
        self.records,self.events,self.arrivals = [],[],[]
        self.counts = Counter()
        self._options = options or {}
        for m in range(self.m):
            if self.mode=="batch" or m<max(1,self.m//2):
                self._activate(m)
            else:
                heapq.heappush(self.arrivals,(float(self.rng.uniform(1.,max(1.1,self.horizon/3))),m))
        self.next_event = self._next_event()
        return self.observation(),{}

    def _activate(self,m):
        bay = SingleBayEnv(self.cfg)
        opt = {"mix":self.mix}
        if "regimes" in self._options:
            opt["regime"] = self._options["regimes"][m]
        bay.reset(seed=int(self.rng.integers(2**31)),options=opt)
        self.bays[m] = bay
        self.birth[m] = self.time
        self._refresh(m)
        self.counts["arrived"] += 1
        self.events.append((self.time,"arrival",m))

    def _refresh(self,m):
        bay = self.bays[m]
        self.features[m] = bay.features()
        self.actions_available[m] = bay.action_mask(self.safe_masks)[:3]
        e = bay.belief.evaluation()
        self.demand[m] = ((0,0,1) if e.cert.any() else (0,1,1) if e.closed else (1,0,0))
        if bay.status!="active":
            self.demand[m] = False

    def _next_event(self):
        return min(self.eta.min(),self.turn_eta.min(),self.arrivals[0][0] if self.arrivals else np.inf)

    def positions(self):
        return self.start+(self.time-self.departure)[:,None]*self.velocity

    def observation(self):
        if self._snapshot is None:
            arrays = dict(robot_state=self.state,capabilities=self.capabilities,speeds=self.speeds,
                          target_bay=self.target,skill=self.skill,positions=self.bay_xy,
                          bay_features=self.features,demand=self.demand,locks=self.lock,
                          intentions=self.intentions,available=self.actions_available)
            self._motion_epoch = self.time
            span = max(0.,min(self.next_event,self.horizon)-self.time)
            # Within a leg the analytical trajectory is affine. Cache regular
            # ticks only until the next event; reassignment discards the table.
            offsets = self.dt*np.arange(1+min(64,int(span/self.dt)))
            self._motion_xy = self.positions()[None,:,:]+offsets[:,None,None]*self.velocity
            self._motion_eta = (self.eta-self.time)[None,:]-offsets[:,None]
            self._motion_xy.flags.writeable = self._motion_eta.flags.writeable = False
            self._snapshot = {name:arr.copy() for name,arr in arrays.items()}
            for arr in self._snapshot.values():
                arr.flags.writeable = False
        obs = self._snapshot.copy()
        tick = round((self.time-self._motion_epoch)/self.dt)
        if 0<=tick<len(self._motion_xy) and abs(self.time-self._motion_epoch-tick*self.dt)<1e-9:
            xy,eta = self._motion_xy[tick],self._motion_eta[tick]
        else:
            xy,eta = self.positions(),self.eta-self.time
        obs.update(time=self.time,robot_positions=xy,eta=eta,deadline_slack=self.horizon-self.time)
        return obs

    def action_mask(self,i):
        if self.state[i]==2 or (self.state[i]==1 and not self.revision):
            return np.zeros((self.m,3),bool)
        mask = (self.actions_available & self.capabilities[i].astype(bool) &
                (self.lock[:,None]<0) & (self.intentions==0))
        if self.state[i]==1:
            mask[self.target[i],self.skill[i]] = True
        return mask

    def _release(self,i):
        m,k = self.target[i],self.skill[i]
        self.start[i] += (self.time-self.departure[i])*self.velocity[i]
        self.velocity[i] = 0.
        self.departure[i] = self.time
        self.turn_eta[i] = np.inf
        self.intentions[m,k] -= 1
        if self.lock[m]==i:
            self.lock[m] = -1
        self.target[i],self.skill[i],self.state[i],self.eta[i] = -1,-1,0,np.inf

    def _dispatch(self,commands):
        for i,assignment in sorted(commands.items()):
            if not 0<=i<self.n:
                raise ValueError("invalid robot")
            if self.state[i]==2:
                continue
            if self.state[i]==1 and not self.revision:
                continue
            if assignment is None:
                if self.state[i]==1:
                    self._release(i)
                    self.counts["wasted_assignments"] += 1
                    self.events.append((self.time,"cancel",i))
                continue
            m,k = assignment[:2]
            k = ACTIONS.index(k) if isinstance(k,str) else int(k)
            if not 0<=m<self.m or not 0<=k<3:
                raise ValueError("invalid bay/skill")
            if (m,k)==(self.target[i],self.skill[i]) or not self.action_mask(i)[m,k]:
                continue
            if self.state[i]==1:
                self._release(i)
                self.counts["revisions"] += 1
                self.counts["wasted_assignments"] += 1
            delta = self.bay_xy[m]-self.start[i]
            speed = self.speeds[i]
            duration = np.linalg.norm(delta)/speed
            self.velocity[i] = delta/duration if duration>0 else 0.
            if self.layout=="aisles" and np.all(abs(delta)>1e-9):
                # Depot lanes and rows/columns form a rectilinear aisle graph.
                # A revision halfway along a row must first reach a column.
                on_row = np.any(abs(self.bay_xy[:,1]-self.start[i,1])<1e-9)
                first,second = (0,1) if on_row else (1,0)
                self.turn_xy[i] = self.start[i]
                self.turn_xy[i,first] = self.bay_xy[m,first]
                self.turn_eta[i] = self.time+abs(delta[first])/speed
                self.velocity[i] = 0.
                self.velocity[i,first] = np.sign(delta[first])*speed
                self.after_turn[i] = 0.
                self.after_turn[i,second] = np.sign(delta[second])*speed
                duration = abs(delta).sum()/speed
            self.departure[i] = self.time
            self.target[i],self.skill[i],self.eta[i],self.state[i] = m,k,self.time+duration,1
            self.intentions[m,k] += 1
            self.counts["assignments"] += 1
            self.events.append((self.time,"dispatch",i,m,k))

    def _arrive(self,i):
        m,k = self.target[i],self.skill[i]
        if self.lock[m]>=0 or not self.actions_available[m,k]:
            self._release(i)
            self.counts["wasted_assignments"] += 1
            self.events.append((self.time,"stale_arrival",int(i),int(m),int(k)))
            return
        self.start[i] = self.bay_xy[m]
        self.velocity[i] = 0.
        self.departure[i] = self.time
        self.lock[m],self.state[i] = i,2
        self.eta[i] = self.time+(self.cfg.view_time,self.cfg.clear_time,self.cfg.grasp_time)[k]
        self.events.append((self.time,"service_start",int(i),int(m),int(k)))

    def _finish_service(self,i):
        m,k = self.target[i],self.skill[i]
        bay = self.bays[m]
        old_dist = bay.disturbance
        _,reward,_,_,info = bay.step(ACTIONS[k])
        reward -= .15*(bay.disturbance-old_dist)+.1*info.get("wasted",False)
        self._release(i)
        self._refresh(m)
        self.events.append((self.time,"service_end",int(i),int(m),dict(info)))
        if bay.status!="active" or not self.actions_available[m].any():
            if bay.status=="active":
                bay.status = "budget"
            self._archive(m)
        return reward

    def _archive(self,m):
        self.records.append(dict(self.bays[m].diagnostics(),bay=m,arrival=self.birth[m],end=self.time))
        self.bays[m] = None
        self.features[m,10] = 0
        self.actions_available[m] = self.demand[m] = False
        # Intentions refer to this task instance. Clear travellers before a
        # dynamic arrival reuses the same physical bay.
        for i in np.flatnonzero(self.target==m):
            self._release(i)
            self.counts["wasted_assignments"] += 1
        if self.mode=="dynamic":
            heapq.heappush(self.arrivals,(self.time+float(self.rng.uniform(1.,6.)),m))

    def step(self,commands=None):
        if self.time>=self.horizon or (self.mode=="batch" and len(self.records)==self.m):
            raise RuntimeError("episode has ended")
        if commands:
            self._snapshot = None
            self._dispatch(commands)
            self.next_event = self._next_event()
        end = min(self.time+self.dt,self.horizon)
        prev = self.time
        reward = 0.
        while self.next_event<=end:
            self._snapshot = None
            self.time = self.next_event
            while self.arrivals and self.arrivals[0][0]<=self.time:
                _,m = heapq.heappop(self.arrivals)
                self._activate(m)
            for i in np.flatnonzero(self.turn_eta<=self.time):
                self.start[i] = self.turn_xy[i]
                self.departure[i] = self.time
                self.velocity[i] = self.after_turn[i]
                self.turn_eta[i] = np.inf
            # Complete services before simultaneous arrivals compete for a lock.
            for i in np.flatnonzero((self.eta<=self.time)&(self.state==2)):
                reward += self._finish_service(i)
            for i in np.flatnonzero((self.eta<=self.time)&(self.state==1)):
                self._arrive(i)
            self.next_event = self._next_event()
            if self.mode=="batch" and len(self.records)==self.m:
                end = self.time
                break
        self.time = end
        done = self.mode=="batch" and len(self.records)==self.m
        return self.observation(),reward-.01*(end-prev),done,self.time>=self.horizon and not done,{}

    def diagnostics(self):
        """Privileged episode accounting. AWAR = wasted assignments / assignments."""
        tasks = self.records+[dict(b.diagnostics(),bay=i,arrival=self.birth[i],end=self.time)
                              for i,b in enumerate(self.bays) if b is not None]
        def summary(rows):
            total = len(rows)
            retrieved = sum(r["status"]=="retrieved" for r in rows)
            return dict(tasks=total,retrieved=retrieved,retrieval_rate=retrieved/max(1,total),
                        views=sum(r["views"] for r in rows),wasted_views=sum(r["wasted_views"] for r in rows),
                        clearings=sum(r["clears"] for r in rows),disturbance=sum(r["disturbance"] for r in rows))
        return dict(**summary(tasks),makespan=self.time,AWAR=self.counts["wasted_assignments"]/
                    max(1,self.counts["assignments"]),assignment_counts=dict(self.counts),
                    per_regime={r:summary([t for t in tasks if t["regime"]==r]) for r in "DVB"},
                    events=list(self.events))
