"""CORAL-2.0 compound paired 3-fleet experiment. All writes stay in this directory."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
from importlib import metadata
import hashlib, json, os, platform, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
PERC_DIR=BASE/'perception_clearing'
FLEET_DIR=BASE/'fleet_async'
sys.path[:0]=[str(FLEET_DIR),str(PERC_DIR),str(BASE)]
from radio_audit import radio_episode
from fleet_core import physical
from fleet_core.core import BSC, write
import async_lease_runner as ar
import meas_perception as c2
from perception_clearing.design import patch as mask_patch
from marl import env_wrapper as ew
from coral.raycast_sensor import render
from coral.corridor_belief import CorridorBelief
assert Path(ar.__file__).parent==FLEET_DIR and c2.ROOT==PERC_DIR and physical.ROOT==FLEET_DIR
assert BSC==[('SA-Het','Balanced','batch'),('MA-Het','Balanced','batch'),('MA-Het','Balanced','dynamic')]
SEEDS=range(8000000,8000050)
CONDITIONS={'nominal_sync':(0.,0.),'flip5_async':(3.,.15),'patch5_async':(3.,.15)}
ARMS={'baseline':('v1','Naive-Async'),'lease_only':('v1','Balanced'),
      'perc_only':('soft_anchor','Naive-Async'),'unified':('soft_anchor','Balanced')}
WORKERS=50

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

@lru_cache(maxsize=256)
def template(reg,seed,clutter):
    key=f'{seed%97:02d}/{reg}-{seed}-{clutter}.json'
    folder=FLEET_DIR/'scenes' if (FLEET_DIR/'scenes'/key).is_file() else ROOT/'scenes'
    scene=ew.scene_template(reg,seed,clutter,str(folder))
    scene_hashes[key]=sha(folder/key)
    return scene

class SensorBay(ew.Bay):
    def initialize(self,template,sensor_seed):
        self.sensor_seed=sensor_seed
        super().initialize(template,sensor_seed)
    def _observe(self,view):
        if self.sensor!='patch5_async':
            return super()._observe(view)
        depth,seg,pose=render(self._scene,view,self.config,self.rng)
        rng=np.random.default_rng([self.sensor_seed,view,self.clears,94021])
        seg=mask_patch(seg,5,rng)
        self.frame_current=True
        self.last_frame=depth,seg,pose
        self.belief.update(depth,seg,pose)
        self.views+=1
        self._cached_eval=self._cached_gains=None

def episode(ep):
    global scene_hashes
    scene_hashes={}
    template.cache_clear()
    path=ROOT/'rows'/f'{ep}.json'
    if path.exists():
        return ep,'already saved'
    rows=[]
    for sensor,point in CONDITIONS.items():
        SensorBay.sensor=sensor
        def bay(cfg):
            return SensorBay(replace(cfg,seg_noise=.05 if sensor=='flip5_async' else 0.))
        for engine,belief in [('v1',CorridorBelief),('soft_anchor',c2.build_belief)]:
            physical.NODES.clear()
            with patch.object(physical,'template',template), patch.object(physical,'Bay',bay), patch.object(ew,'CorridorBelief',belief):
                for arm,(perception,method) in ARMS.items():
                    if perception!=engine:continue
                    for sc in BSC:
                        r=radio_episode(sc,ep,method,point=point,n=9,m=18)
                        assert r['arrived']==18 if sc[-1]=='batch' else r['arrived']>=18 and r['makespan']==120
                        assert 0<=r['v_false']<=r['v_count']<=r['arrived'] and r['v_count']>0
                        assert r['stale_collision']<=r['stale_executions']<=r['physical_starts'] and r['physical_starts']>0
                        assert r['stale_collision']<=r['all_collision']
                        assert np.isclose(r['awar'],r['wasted_bits']/max(1,r['dispatched_bits']))
                        assert np.isclose(r['throughput'],60*r['retrieved']/r['makespan'])
                        keep=('sc','ep','throughput','makespan','retrieval_pct','v_false','v_count','physical_starts','stale_executions',
                              'all_collisions_instabilities','awar_pct','wasted_bits','dispatched_bits','revisions_per_episode',
                              'net_updates','direct_robot_updates','cascaded_robot_updates','direct_revision_radius_pct',
                              'cascaded_revision_radius_pct','cascaded_revision_max_pct','reach_histogram','sent','dropped')
                        rows.append(dict(arm=arm,sensor=sensor,completed_items=r['retrieved'],arrived_bays=r['arrived'],
                            stale_linked_events=r['stale_collision'],direct_max_robots=r['direct_revision_max_robots'],
                            v_false_pct=100*r['v_false']/r['v_count'],stale_start_pct=100*r['stale_executions']/r['physical_starts'],
                            **{k:r[k] for k in keep}))
    assert len(rows)==36
    write(path,dict(episodes=rows,scene_hashes=scene_hashes))
    return ep,len(rows),len(scene_hashes)

def manifest():
    c2.frozen_config()
    sources={Path(m.__file__).resolve() for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and Path(m.__file__).is_file() and Path(m.__file__).resolve().is_relative_to(BASE)}
    sources.update([ROOT/'matrix.py',PERC_DIR/'design.py',FLEET_DIR/'locked.json',FLEET_DIR/'posterior.json',FLEET_DIR/'calibration.json',
                    FLEET_DIR/'fleet_core/libassign.so',PERC_DIR/'frozen_config.json',PERC_DIR/'scene_index.json'])
    env={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','CUDA_VISIBLE_DEVICES','PYTHONHASHSEED')}
    assert all(v=='1' for k,v in env.items() if k.endswith('THREADS'))
    return dict(sources={str(f.relative_to(BASE)):sha(f) for f in sorted(sources)},system=platform.platform(),python=sys.version,
        versions={p:metadata.version(p) for p in ('numpy','torch')},env=env,workers=WORKERS,split='test',seeds=list(SEEDS),
        fleets={'/'.join(sc):dict(n=9,m=18,horizon_s=90 if sc[2]=='batch' else 120) for sc in BSC},
        conditions={k:dict(delay_s=d,drop=p,pixel_flip=.05 if k=='flip5_async' else 0,patch_width=5 if k=='patch5_async' else 0) for k,(d,p) in CONDITIONS.items()},
        arms=ARMS,balanced=ar.OPERATING['Balanced'],proposer='FLEET_DIR local PipeMatch, frozen posterior, primitive single-bay service',
        pairing='Same test seeds, slot generation and sensor seeds across arms. Packet sequences and dynamic arrivals can diverge. FLEET_DIR test seeds reused.',
        sensor='PERC_DIR soft anchor vs v1. Level 0 independent object-pixel flips. Level 1 PERC_DIR fixed-width boundary patches, RNG [sensor_seed,view,clears,94021].')

if __name__=='__main__':
    config=manifest()
    (ROOT/'rows').mkdir(exist_ok=True)
    path=ROOT/'runtime_design.json'
    if path.exists():
        assert json.loads(path.read_text())==json.loads(json.dumps(config))
    else:write(path,config)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for done in pool.map(episode,SEEDS):
            print(done,flush=True)
