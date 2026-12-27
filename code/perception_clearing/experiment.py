"""Sensor noise and observation-only episode initialization."""
import numpy as np
from coral.config import TARGET, OBSTACLE
from coral.single_bay_env import SingleBayEnv
from coral.raycast_sensor import render
from run_layer1_single_bay import FrameNoise
from belief import GRID, TimedBelief, SpatialBelief


def patch_noise(seg, rng):
    obj=seg>=OBSTACLE
    padded=np.pad(seg,1,mode='edge')
    win=np.lib.stride_tricks.sliding_window_view(padded,(3,3))
    edge=obj & (np.min(win,axis=(2,3))!=np.max(win,axis=(2,3)))
    coords=np.argwhere(edge)
    if not len(coords):
        return seg
    flips=np.zeros_like(obj)
    for _ in range(rng.integers(2,4)):
        y,x=coords[rng.integers(len(coords))]
        h,w=rng.integers(3,6,size=2)
        y0=max(0,min(seg.shape[0]-h,y-h//2))
        x0=max(0,min(seg.shape[1]-w,x-w//2))
        flips[y0:y0+h,x0:x0+w]=True
    out=seg.copy()
    out[flips & obj]=OBSTACLE+TARGET-seg[flips & obj]
    return out


def belief_for(cfg,m,i):
    return TimedBelief(cfg,m==1) if m<2 else SpatialBelief(cfg,GRID[i],m>=3)


class ProbeEnv(SingleBayEnv):
    def initialize(self,scene,seed,sensor,method,setting):
        self._scene=scene.copy()
        self.sensor_seed=seed
        self.sensor=sensor
        self.belief=belief_for(self.config,method,setting)
        self.elapsed=self.disturbance=0.
        self.views=self.clears=self.grasps=self.wasted_views=0
        self.status='active'
        self.events=[]
        self._observe(0)
        return self.observation()
    def _observe(self,view):
        rng=FrameNoise(self.sensor_seed,view,self.clears,self.config.noise_scale)
        depth,seg,pose=render(self._scene,view,self.config,rng)
        if self.sensor=='structured_patch_noise':
            patch_rng=np.random.default_rng(np.random.SeedSequence([self.sensor_seed,view,self.clears,94021]))
            seg=patch_noise(seg,patch_rng)
        self.frame_current=True
        self.last_frame=(depth,seg,pose)
        self.belief.update(depth,seg,pose)
        self.views+=1
