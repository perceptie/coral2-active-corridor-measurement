import json, pickle, os
from pathlib import Path
import numpy as np
from .physical import Slot, NODES, ROOT, PHASE1
from .calibrate import slot_key, predictors
from marl.env_wrapper import EventEnv, RULE
BASE_SCHED = ROOT/'e2'
FLEETS={'Clearer-Bottleneck':[(1,0,0)]*4+[(0,1,0)]+[(0,0,1)]*4,
        'Scout-Bottleneck':[(1,0,0)]+[(0,1,0)]*4+[(0,0,1)]*4,
        'Picker-Bottleneck':[(1,0,0)]*4+[(0,1,0)]*4+[(0,0,1)],
        'Skewed-MA':[(1,0,1)]+[(1,0,0)]*6+[(0,1,1)]*2}
MAIN=[(t,m,'batch') for t in ('SA-Het','MA-Het') for m in ('View-Heavy','Balanced','Block-Heavy')]+[(t,'Balanced','dynamic') for t in ('SA-Het','MA-Het')]
STRESS=[(t,m,'batch') for t in FLEETS for m in ('Balanced','Block-Heavy')]
BSC=[MAIN[i] for i in (1,4,7)]
COEF=np.array(json.loads((ROOT/'calibration.json').read_text())['coef'])
METRICS=('retrieval_rate','retrieved','arrived','throughput','awar','revisions_per_episode','decisions','compute_ms_per_decision','makespan')
def write(path,data):
    path=Path(path)
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,default=lambda x:x.item()))
    tmp.replace(path)
def prime(ep):
    NODES.clear()
    path=BASE_SCHED/f'cache/nodes_{ep}.pkl'
    if path.exists():
        with path.open('rb') as f: NODES.update(pickle.load(f))
def row(env,sc,ep,method):
    data=env.metrics()
    return dict(ep=ep,sc='/'.join(sc),method=method,**{k:data[k] for k in METRICS})
class PhysicalEnv(EventEnv):
    def __init__(self,sc,split,n=9,m=18,method=RULE):
        team,mix,mode=sc
        super().__init__(method,n=n,m=m,team=team if team not in FLEETS else 'SA-Het',mix=mix,mode=mode,split=split,horizon=120. if mode=='dynamic' else 90.)
        if team in FLEETS: self.capabilities[:]=FLEETS[team]
    def _activate(self,m):
        key=slot_key(self.split,self.episode_seed,m,int(self.generation[m]),self.mix)
        self.generation[m]+=1
        self.bays[m]=getattr(self,'slot_factory',Slot)(self.cfg,key)
        self.birth[m]=self.time
        self.first_service[m]=np.nan
        self._refresh(m)
        self.counts['arrived']+=1
        self.events.append((self.time,'arrival',m))
