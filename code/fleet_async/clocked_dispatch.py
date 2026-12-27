"""1 ms controller refractory period; apply every intervening physical event at its own time."""
import fcntl
import time
import numpy as np
from hybmatch_dispatch import ROOT, SEEDS, load_policy, run_episode
from fleet_core.core import BSC, prime, write
from fleet_core.pipe import Engine
PERIOD=.001

class ClockedEngine(Engine):
    def advance(self,deadline):
        now=self.time
        if hasattr(self,'last_dispatch'):
            self.min_gap=min(self.min_gap,now-self.last_dispatch)
        else:
            self.min_gap=float('inf')
            self.deferred=0
        self.last_dispatch=now
        earliest=min(self.horizon,now+PERIOD)
        super().advance(deadline)
        if self.time<earliest and not self.end():
            self.deferred+=1
            while self.time<earliest and not self.end():
                # Service, turn, arrival and evidence propagation retain real timestamps.
                super().advance(min(self._next_event(),earliest))

def run_clocked(sc,ep,n,m,seed=None):
    engines=[]
    def make(*args):
        env=ClockedEngine(*args)
        engines.append(env)
        return env
    r=run_episode(sc,ep,n=n,m=m,env_factory=make,policy=None if seed is None else load_policy(seed))
    env=engines[0]
    assert env.min_gap>=PERIOD-1e-10 and env.decisions<=int(env.horizon/PERIOD)+1,(ep,n,env.min_gap,env.decisions)
    r.update(method='PipeMatch-1ms' if seed is None else 'HybMatch-1ms',train_seed=0 if seed is None else seed,
             n=n,m=m,min_dispatch_gap_s=env.min_gap,deferred_wakes=env.deferred,control_floor_ms=1000*PERIOD,
             fraction_decisions_over_1ms=float(np.mean(np.asarray(env.times)>1.)),max_decision_ms=max(env.times))
    # These offline counters in run_episode integrate just its first requested
    # step, so do not use them when extra physical events are consumed internally.
    for k in ('travel_robot_s','observation_robot_s'):r.pop(k,None)
    return r

def run():
    dest=ROOT/'clocked';dest.mkdir(exist_ok=True)
    for ep in range(8000000,8000050):
        path=dest/f'{ep}.json'
        if path.exists():continue
        with (ROOT/'tmp'/f'clocked_{ep}.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if path.exists():continue
            prime(ep);tic=time.monotonic()
            rows=[run_clocked(BSC[0],ep,n,m,seed) for n,m in ((6,12),(9,18),(36,96)) for seed in (None,*SEEDS)]
            write(path,rows)
            print('clocked',ep,round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':run()

