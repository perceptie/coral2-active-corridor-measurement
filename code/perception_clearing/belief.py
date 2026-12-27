"""Observation-only spatial e-processes. Arrays indexed by fixed world voxels and registered grasps."""
from dataclasses import dataclass, replace
import time
import numpy as np
from coral.config import LOW, HIGH, CELL, SHAPE, MISS, WALL, TARGET, OBSTACLE
from coral.corridor_belief import CorridorBelief, Evaluation, N, K, traversal
from coral.physics_push_grasp import COS, SIN, SLOPE, Z, parts
from coral.raycast_sensor import rays

@dataclass(frozen=True)
class Setting:
    alpha: float
    p_blk: float
    p_free: float
    support: int
    bin_m: float
    margin: float
    beta: float = .90
    alpha_free: float = .15

# Prespecified joint candidate settings. Full protocols frozen before held-out evaluation.
GRID = (Setting(.05,.12,.12,3,.022,.002), Setting(.05,.18,.12,4,.028,.0035))

def factor(x,p,beta):
    return (1-beta)/(1-p) + np.asarray(x)*(beta-p)/(p*(1-p))

def median_mask(seg):
    # Majority restricted to the binary object mask. The underlying geometry/holes are measured.
    obj=seg>=OBSTACLE
    padded=np.pad(seg,1,mode='edge')
    windows=np.lib.stride_tricks.sliding_window_view(padded,(3,3))
    obs=(windows==OBSTACLE).sum(axis=(2,3))
    tgt=(windows==TARGET).sum(axis=(2,3))
    out=seg.copy()
    out[obj & (obs>tgt)]=OBSTACLE
    out[obj & (tgt>obs)]=TARGET
    return out

def clean_surfaces(depth,seg):
    # Local semantic likelihood for target localization and blocker attribution only.
    d=np.pad(depth,1,mode='edge')
    s=np.pad(seg,1,mode='edge')
    ds=np.lib.stride_tricks.sliding_window_view(d,(3,3))
    ss=np.lib.stride_tricks.sliding_window_view(s,(3,3))
    with np.errstate(invalid='ignore'):
        near=np.abs(ds-depth[:,:,None,None])<.015
    obs=((ss==OBSTACLE)&near).sum(axis=(2,3))
    tgt=((ss==TARGET)&near).sum(axis=(2,3))
    out=seg.copy()
    obj=seg>=OBSTACLE
    out[obj & (obs>tgt)]=OBSTACLE
    out[obj & (tgt>obs)]=TARGET
    return out

def inside_sweeps(pts,center,margin=0.,entry=False):
    """Metric point within the continuous inbound sweep (optionally first insertion coordinate)."""
    dx,dy=(pts[:,:2]-center).T
    u=COS[:,None]*dx+SIN[:,None]*dy
    v=-SIN[:,None]*dx+COS[:,None]*dy
    z=pts[:,2]-Z[:,None]
    start=-(center[0]+.12)/COS[:,None]
    slope=SLOPE[:,None]
    best=np.full(u.shape,np.inf)
    for a,e,off,w,h in parts():
        off=np.broadcast_to(off,(K,))[:,None]
        lo=np.maximum(start,u-e+margin)
        hi=np.minimum(0.,u-a-margin)
        sl=np.maximum(slope,1e-12)
        lo=np.where(slope>0,np.maximum(lo,(-h+margin-z)/sl),lo)
        hi=np.where(slope>0,np.minimum(hi,(h-margin-z)/sl),hi)
        ok=(abs(v-off)<w-margin)&(lo<hi)&((slope>0)|(abs(z)<h-margin))
        best=np.minimum(best,np.where(ok,lo,np.inf))
    return best if entry else np.isfinite(best)

class TimedBelief(CorridorBelief):
    def __init__(self,config,median=False):
        super().__init__(config)
        self.median=median
        self.view_ms=0.
    def update(self,depth,seg,pose):
        t=time.perf_counter()
        super().update(depth,median_mask(seg) if self.median else seg,pose)
        self.evaluation()
        self.view_ms+=(time.perf_counter()-t)*1000

class SpatialBelief(CorridorBelief):
    def __init__(self,config,setting,adaptive):
        # No test flip probability reaches the inference mechanism.
        super().__init__(replace(config,seg_noise=0.))
        self.s=setting
        self.adaptive=adaptive
        self.view_ms=0.
        self._new_epoch()
    def _new_epoch(self):
        self.log_blk=np.zeros(K)
        self.log_free=np.zeros(N)
        self.osum=np.zeros(N)
        self.nsum=np.zeros(N)
        self.prior_bad=1.
        self.prior_total=10.
        self.tactile=np.zeros(K,bool)
        self.n_views=0
        self.heals=0
        self.estimate=.1
    def _fit_target(self,pts):
        # Once anchored, each corridor names a fixed physical action until a push.
        if self.center is None:
            super()._fit_target(pts)
    def update(self,depth,seg,pose):
        start=time.perf_counter()
        old_anchor=self.center is not None
        processed=clean_surfaces(depth,seg)
        before=self.log_blk>=np.log(1/self.s.alpha)
        super().update(depth,processed,pose)
        flat=depth.ravel()
        labels=seg.ravel()
        ok=np.flatnonzero(np.isfinite(flat)&(labels>=OBSTACLE))
        pts=np.asarray(pose.origin)+rays(pose)[ok]*flat[ok,None]
        grid=np.floor((pts-LOW)/CELL).astype(int)
        keep=((grid>=0)&(grid<SHAPE)).all(axis=1)
        pts,grid,ok=pts[keep],grid[keep],ok[keep]
        idx=np.ravel_multi_index(grid.T,SHAPE)
        is_obs=labels[ok]==OBSTACLE
        counts=np.bincount(idx,minlength=N)
        obs_counts=np.bincount(idx,weights=is_obs,minlength=N)
        hit=counts>0
        beta=self.s.beta
        self.estimate=self.prior_bad/self.prior_total
        if self.adaptive:
            beta=np.clip(1-self.estimate,self.s.p_blk+.02,.99)
        if old_anchor:
            # Geometry-only selection; do not select the strongest semantic score across clusters.
            cell=np.floor((pts-LOW)/self.s.bin_m).astype(int)
            if len(cell):
                dims=tuple(np.ceil((HIGH-LOW)/self.s.bin_m).astype(int)+1)
                ids=np.ravel_multi_index(cell.T,dims)
                ids=np.unique(ids,return_inverse=True)[1]
                mask=inside_sweeps(pts,self.center,self.s.margin)
                corridor,pixel=np.nonzero(mask)
                if len(pixel):
                    groups=ids.max()+1
                    packed=corridor*groups+ids[pixel]
                    weights=np.bincount(packed,minlength=K*groups).reshape(K,groups)
                    votes=np.bincount(packed,weights=is_obs[pixel],minlength=K*groups).reshape(K,groups)
                    pick=weights.argmax(axis=1)
                    n=weights[np.arange(K),pick]
                    active=n>=self.s.support
                    x=votes[np.arange(K),pick][active]/n[active]
                    self.log_blk[active]+=np.log(factor(x,self.s.p_blk,beta))
                else:
                    active=np.zeros(K,bool)
            else:
                active=np.zeros(K,bool)
            # A ray-carved empty corridor discounts past tentative block evidence.
            ray,vox,far=traversal(pose)
            finite=np.isfinite(flat)&(labels!=MISS)
            limit=np.where(finite,flat-(.001+self.cfg.noise_scale*(.002+.005*np.where(finite,flat,0.)**2)),-np.inf)
            free=np.zeros(N,bool)
            free[vox[far<limit[ray]]]=True
            free[hit]=False
            self.log_free[free]+=np.log(factor(1.,self.s.p_free,beta))
            self.log_free[hit]+=np.log(factor(1.-obs_counts[hit]/counts[hit],self.s.p_free,beta))
            swept=free[self._unique][self._inverse]
            free_fraction=np.add.reduceat(swept,self._starts,dtype=int)/self._counts
            self.log_blk[~active & (free_fraction>=.8)]+=np.log(factor(0.,self.s.p_blk,beta))
        # The current frame can change only future bets. Site weights give one comparison per repeated voxel.
        shared=hit & (self.nsum>0)
        old=self.osum[shared]/self.nsum[shared]
        new=obs_counts[shared]/counts[shared]
        self.prior_bad+=np.sum(old*(1-new)+(1-old)*new)
        self.prior_total+=shared.sum()
        self.osum[hit]+=obs_counts[hit]/counts[hit]
        self.nsum[hit]+=1
        self.n_views+=1
        self.heals+=int(np.sum(before & (self.log_blk<np.log(1/self.s.alpha))))
        self._eval=self._gains=self._attribution=None
        self.evaluation()
        self.view_ms+=(time.perf_counter()-start)*1000
    def evaluation(self):
        if self._eval is not None:
            return self._eval
        if self.center is None:
            return super().evaluation()
        valid=self._kin.copy()
        # Each swept voxel must clear its own unsafe-null test.
        vals=self.log_free[self._unique][self._inverse]
        pending=vals<np.log(1/self.s.alpha_free)
        unknown=np.add.reduceat(pending,self._starts,dtype=int)
        blk=valid & ((self.log_blk>=np.log(1/self.s.alpha))|self.tactile)
        cert=valid & ~blk & (unknown==0)
        amb=valid & ~blk & ~cert
        weakest=np.minimum.reduceat(vals,self._starts)
        score=np.where(valid & ~blk,1/(1+np.exp(-np.clip(weakest,-45,45))),0)
        self._eval=Evaluation(cert,amb,blk,valid,unknown,blk.astype(int),score)
        return self._eval
    def invalidate_push(self,*args):
        super().invalidate_push(*args)
        self._new_epoch()
    def touch(self,i,point):
        self.tactile[i]=True
        if point is not None:
            self.tactile |= inside_sweeps(np.asarray([point]),self.center)[:,0]
        self._eval=self._gains=self._attribution=None
