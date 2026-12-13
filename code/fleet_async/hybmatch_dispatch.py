"""CORAL fleet dispatcher. Decisions use public geometry, intentions and current evidence."""
from functools import lru_cache
from pathlib import Path
import json
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
PHASE1 = ROOT.parent / 'phase1_code'
for path in [PHASE1/'code', PHASE1, PHASE1/'experiments']:
    if str(path) not in sys.path:
        sys.path.append(str(path))
from fleet_core import pipe
from fleet_core.core import row
PARAMS = json.loads((ROOT/'locked.json').read_text())['params']
SEEDS = (101, 202, 303)
SHAPES = [(26, 96), (96,), (96, 80), (80,), (80, 6), (6,)]

class EdgePotential:
    """Shared bay MLP with pooled fleet context and a robot-conditioned linear readout."""
    def __init__(self, weights):
        self.weights = tuple(np.ascontiguousarray(x, dtype=np.float32) for x in weights)
        if [a.shape for a in self.weights] != SHAPES:
            raise ValueError('Invalid HybMatch weights')

    @classmethod
    def initial(cls, rng):
        weights = [rng.normal(0, 1/np.sqrt(s[0]), s) if len(s)==2 else np.zeros(s) for s in SHAPES]
        weights[-2] *= .001
        return cls(weights)

    def __call__(self, env, robots, bays, stages, trip, demand):
        # Pool over all robots for geometry downstream of the current service.
        w1,b1,w2,b2,w3,b3 = self.weights
        features = np.empty((len(bays),26), np.float32)
        features[:,:12] = env.features[bays]
        features[:,[4,7,8,9]] /= [100.,13.,8.,env.cfg.bay_budget]
        features[:,12:15] = np.eye(3)[stages]
        features[:,15] = env.hp[bays]
        features[:,16] = env.prob[bays]
        features[:,17] = (env.time-env.birth[bays])/env.horizon
        features[:,18] = env.time/env.horizon
        features[:,19:22] = env.capabilities.sum(0)/env.n
        coords = env.positions()
        downstream = np.abs(coords[:,None]-env.bay_xy[bays]).sum(2)/env.speeds[:,None]
        for skill in range(3):
            features[:,22+skill] = np.min(downstream[env.capabilities[:,skill]>0],axis=0)/env.length
        features[:,25] = np.minimum(4, demand[stages])/4
        h = np.tanh(features@w1+b1)
        z = np.tanh(h@w2+b2)@w3+b3
        stay = env.target[robots,None]==bays
        return 8*(z[:,0] + env.capabilities[robots]@z[:,1:4].T
                  + z[:,4]*np.minimum(trip/env.length,2) + z[:,5]*stay)

    def save(self, path):
        np.savez(path, *self.weights)

@lru_cache(maxsize=3)
def load_policy(seed=101):
    if seed not in SEEDS:
        raise ValueError(f'Unknown training seed {seed}')
    with np.load(ROOT/'weights'/f'hybmatch_{seed}.npz', allow_pickle=False) as data:
        return EdgePotential([data[f'arr_{i}'] for i in range(len(SHAPES))])

def dispatch(env, policy=None, params=None):
    """Apply a single event decision to a fleet_core.pipe.Engine-compatible environment."""
    env.edge_potential = policy
    pipe.schedule(env, PARAMS if params is None else params, 'PipeMatch')

def enlarge(env, factor):
    if factor <= 0:
        raise ValueError('Spatial factor must be positive')
    env.length *= factor
    env.bay_xy *= factor
    env.depots *= factor

def run_episode(scenario, episode, *, policy=None, method='PipeMatch', split='test',
                n=9, m=18, spatial_factor=1., env_factory=pipe.Engine, slot_factory=None):
    """Optional factory supplies the perception-backed slot (or an entire compatible engine)."""
    env = env_factory(scenario, split, n, m)
    if slot_factory is not None:
        env.slot_factory=slot_factory
    enlarge(env, spatial_factor)
    env.reset(seed=episode)
    env.edge_potential=policy
    travel_time=0.
    while not env.end():
        t=time.perf_counter_ns()
        pipe.schedule(env, PARAMS, method)
        env.times.append((time.perf_counter_ns()-t)*1e-6)
        deadline=min(env._next_event(),env.horizon)
        # Robot-seconds moving; stationary reservations have zero velocity.
        dt=deadline-env.time
        travel_time+=dt*np.count_nonzero((env.state==1)&(env.velocity!=0).any(1))
        env.advance(deadline)
    env.decisions=len(env.times)
    env.compute_seconds=sum(env.times)*.001
    stats=row(env,scenario,episode,method)
    # Count right-censored first-service waits with exact recorded arrival/end times.
    intervals=[(r['arrival'],r['first_service'],r['end']) for r in env.records]
    intervals += [(env.birth[j],env.first_service[j],env.time) for j,b in enumerate(env.bays) if b is not None]
    restricted_wait=np.mean([(start if np.isfinite(start) else end)-birth for birth,start,end in intervals])
    # Count only realized observation robot-seconds, including censoring at the horizon.
    observe_seconds=sum(min(1.6,env.time-e[0]) for e in env.events if e[1]=='service_start' and e[4]==0)
    return dict(stats,**env.extra(),mean_wait_s=float(restricted_wait),
                travel_robot_s=float(travel_time),observation_robot_s=float(observe_seconds),
                physical_starts=sum(e[1]=='service_start' and e[4] in (1,2) for e in env.events),
                stop_actions=0,compute_with_posterior_ms=(sum(env.times)+env.posterior_ms)/max(1,env.decisions),
                decision_p95_ms=float(np.percentile(env.times,95)),match_avg_ms=float(np.mean(env.match_times)) if env.match_times else 0.)

