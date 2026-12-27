"""Pre-specified matrix. Identical Full rows are shared across tables."""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
import numpy as np
import meas_perception as m
from coral.config import SimConfig, OBSTACLE, TARGET, GRASPS
from coral.raycast_sensor import render, rays
from coral.scene_3d import generate_scene
from coral import physics_push_grasp as physics
from coral.corridor_belief import CorridorBelief
from belief import TimedBelief, clean_surfaces
from layer1_baselines import Policy
from run_layer1_single_bay import FrameNoise
import experiment as ex
import layer
from shelf import chain, generate, shape_physics

OUT = m.ROOT
PARAMS = m.frozen_parameters()['controller_params']
SCENE_INDEX = json.loads((OUT/'scene_index.json').read_bytes())
TH = m.frozen_config()
ALPHAS = (.005, .01, .02, .05, .1, .2)
DEPTH = dict(zip(('0.5x_depth','nominal','1.5x_depth','2x_depth','3x_depth'),(.5,1.,1.5,2.,3.)))
FLIPS = dict(zip(('nominal','pixel_flip_2pct','pixel_flip_5pct','pixel_flip_10pct','pixel_flip_15pct'),(0.,.02,.05,.1,.15)))
PATCH = dict(zip(('structured_patch_3x3','structured_patch_e3','structured_patch_5x5','structured_patch_7x7'),(3,0,5,7)))
PERSIST = 'view_persistent_3d_mislab'
ROC = ('pixel_flip_5pct','pixel_flip_10pct','structured_patch_e3','structured_patch_5x5')
CORE = ('nominal','2x_depth',*ROC,PERSIST)
BLIND = ('nominal',*ROC,PERSIST)
ALL = (*CORE,*(s for s in {**DEPTH,**FLIPS,**PATCH} if s not in CORE))
METRO = ('v1','robust','full')
KEY = ('v1','filter','robust','full')
ARMS = ('v1','filter','robust','corrob','full','calibrated','full_no_lr')
SUITE = ('full','no_dag','v1','aff','vol','lateral')
CHAIN = ('full','no_dag','v1','lateral')
PARITY = ('full','v1','collision')
SPLITS = {'cal': [*range(1800000,1800030),*range(1850000,1850030)],
          'held': list(range(1900000,1900100)), 'blind': list(range(2900000,2900050)),
          'raw': list(range(2500000,2500150)), 'chain': list(range(2600000,2600060))}
def arm_for(a):
    return {0.05:'full',0.1:'calibrated'}.get(a,f'full_lr{round(1/a)}')
ALPHA = {arm_for(a):a for a in ALPHAS}

def cells(stage):
    if stage in ('chain','raw'):
        return [('nominal',k,'B') for k in (CHAIN if stage=='chain' else SUITE)]
    if stage in ('cal','blind'):
        return [(s,k,'B') for s in (CORE if stage=='cal' else BLIND) for k in (METRO if stage=='cal' else KEY)]
    assert stage=='held'
    data = [('nominal',k,'A') for k in PARITY]
    for s in ALL:
        data.extend((s,k,'B') for k in (ARMS if s in CORE else KEY))
        if s in ROC:
            data.extend((s,k,'B') for k in ALPHA if k not in ARMS)
    return data

def load_scene(stage,seed,reg=None):
    if stage not in ('chain','raw'):
        return generate_scene(reg,seed),'mug',reg
    ref=SCENE_INDEX[str(seed)]
    sku=ref['sku']
    scene=chain(seed)[0] if stage=='chain' else generate(seed,sku)
    if sha(pack(asdict(scene))) != ref['scene_sha256']:
        raise ValueError(f'Generated scene differs from the frozen geometry for seed {seed}')
    return scene,sku,ref['class_name']

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def pack(x):
    return json.dumps(x,default=plain,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()

def save(path,x):
    tmp=path.with_suffix('.part')
    tmp.write_bytes(pack(x))
    tmp.replace(path)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def config(sensor):
    return SimConfig(noise_scale=DEPTH.get(sensor,1.),seg_noise=FLIPS.get(sensor,0.))

class FixedDrop(FrameNoise):
    """Use the same 3% edge-drop probability for every depth multiplier."""
    def random(self,shape):
        u=self.gen.random(shape)
        if self.first:
            u=np.minimum(1.,self.scale*u)
        self.first=False
        return u

def patch(seg,width,rng):
    if width==0: return ex.patch_noise(seg,rng)
    obj=seg>=OBSTACLE
    win=np.lib.stride_tricks.sliding_window_view(np.pad(seg,1,mode='edge'),(3,3))
    coords=np.argwhere(obj & (win.min((2,3))!=win.max((2,3))))
    flip=np.zeros_like(obj)
    if len(coords):
        for _ in range(rng.integers(2,4)):
            y,x=coords[rng.integers(len(coords))]
            y,x=map(int,np.clip([y-width//2,x-width//2],0,np.array(seg.shape)-width))
            flip[y:y+width,x:x+width]=True
    out=seg.copy()
    out[flip&obj]=OBSTACLE+TARGET-seg[flip&obj]
    return out

def frame(scene,seed,view,epoch,sensor):
    cfg=config(sensor)
    rng=FixedDrop(seed,view,epoch,cfg.noise_scale)
    d,raw,p=render(scene,view,replace(cfg,seg_noise=0.),rng)
    s=raw
    if cfg.seg_noise:
        flip=(raw>=OBSTACLE)&(rng.random(d.shape)<cfg.seg_noise)
        s=raw.copy()
        s[flip]=OBSTACLE+TARGET-raw[flip]
    elif sensor in PATCH:
        noise=np.random.default_rng(np.random.SeedSequence([seed,view,epoch,94021]))
        s=patch(raw,PATCH[sensor],noise)
    elif sensor==PERSIST:
        s=layer.persistent(scene,d,raw,p,seed)
    return d,s,p,raw

class Env(ex.ProbeEnv):
    """Frame cache is per immutable initial scene only. Never cache after an action."""
    def _observe(self,view):
        key=(self.sensor,view)
        if self.clears or key not in self.cache:
            f=frame(self._scene,self.sensor_seed,view,self.clears,self.sensor)
            if not self.clears:self.cache[key]=f
        else:
            f=self.cache[key]
        d,s,p,self.raw=f
        self.frame_current=True
        self.last_frame=(d,s,p)
        self.belief.update(d,s,p)
        self.views+=1

class Filter(TimedBelief):
    def update(self,d,s,p):
        super().update(d,clean_surfaces(d,s),p)

class Robust(m.RobustBelief):
    """Frozen robust fit with depth-consistent labels, lock gating, naive odds."""
    def update(self,d,s,p):
        if p.view in self.visited:return
        self.calls+=1
        CorridorBelief.update(self,d,clean_surfaces(d,s),p)
        self.evaluation()

def build(method,cfg,sku,protocol):
    if method in ALPHA or method in ('no_dag','full_no_lr'):
        b=m.Coral2Belief(cfg,TH,sku,method!='no_dag',alpha_cert=ALPHA.get(method,.05),use_lr=method!='full_no_lr')
        return b,m.build_policy(protocol)
    if method=='corrob':
        b=m.Coral2Belief(cfg,TH,sku,False,always_robust=True,use_lr=False)
        b.tier=False  # baseline blocker attribution, identical to Robust
    elif method=='robust':
        b=Robust(cfg,m.GRID[0],False,sku)
    elif method=='filter':
        b=Filter(cfg)
    else:
        assert method in ('v1','aff','vol','collision','lateral')
        b=TimedBelief(cfg)
    params=PARAMS.get(method,{})
    return b,Policy(method if method in ('aff','vol','collision','lateral') else 'coral',protocol,
                    params.get('threshold',0.),params.get('quality',.9))

def locked(b):
    return b.center is not None and bool(getattr(b,'locked',True))
