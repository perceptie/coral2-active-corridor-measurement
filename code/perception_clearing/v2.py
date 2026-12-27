"""Observation-only inference. Immutable anchor epochs separate pose fitting from testing."""
from dataclasses import dataclass, replace
import time
import numpy as np
from components import components
from coral.config import LOW, HIGH, CELL, SHAPE, TARGET, OBSTACLE, MISS, SimConfig
from coral.corridor_belief import CorridorBelief, Evaluation, XYZ, K, N, _geometry, traversal
from coral.raycast_sensor import rays
from belief import inside_sweeps, clean_surfaces, median_mask

@dataclass(frozen=True)
class Setting:
    # Bounded conditional probability of a corridor-wide supported hit under the null.
    p0: float
    support: int
    miss_fraction: float

GRID=(Setting(.04,2,.006),Setting(.08,3,.012))
ALPHA=.05

class RobustBelief(CorridorBelief):
    def __init__(self, cfg, setting=GRID[0], tier=True, sku='mug'):
        # Keep nominal sensing assumptions for every sensor, including exact and 2x depth.
        super().__init__(replace(cfg,noise_scale=1.,seg_noise=0.))
        self.tier=tier
        self.s=setting
        self.sku=sku
        self.view_ms=0.
        self.epoch()

    def epoch(self):
        self.frames=[]
        self.locked=False
        self.points_seen=0
        self.pose_spread=None
        self.e=np.zeros(K)
        self.hits=np.zeros(K,int)
        self.persist=np.zeros(K,int)
        self.seen_sites=[set() for _ in range(K)]
        self.last_xyz=np.full((K,3),np.nan)
        self.last_sites=np.full((K,3),-1,int)
        self.known=np.zeros(N,np.uint8)
        self.bad=self.shared=0
        self.qs=self.qx=0.
        self.prev_speckle=0.
        self.calls=0
        self.risky=False
        self.audit=[]
        self.heals=0

    def invalidate_push(self,*args):
        super().invalidate_push(*args)
        self.epoch()

    def _fit_target(self,pts):
        if self.locked:
            return
        # A bounded rolling collection of early distinct-view support.
        self.frames.append(pts[::max(1,(len(pts)+149)//150)])
        pts=np.concatenate(self.frames)
        if len(pts)<4:
            return
        step=.012
        grid=np.floor((pts-LOW)/step).astype(int)
        dims=tuple(np.ceil((HIGH-LOW)/step).astype(int)+1)
        good=((grid>=0)&(grid<dims)).all(1)
        grid,pts=grid[good],pts[good]
        if len(pts)<4:
            return
        ids=components(grid,dims)
        order=np.argsort(np.bincount(ids))[::-1]
        radial={'mug':.030,'carton':.024,'bottle':.019}[self.sku]
        best=None
        for k in order[:4]:
            p=pts[ids==k]
            if len(p)<4:
                continue
            h=np.quantile(p[:,2],.96)
            sides=p[p[:,2]<h-.005,:2]
            if len(sides)<3:
                sides=p[:,:2]
            if self.sku=='carton':
                # Known SKU is an upright axis-aligned carton; prioritize supported front face.
                a,b=np.quantile(sides,[.08,.92],axis=0)
                center=np.array([a[0]+.024,(a[1]+b[1])/2])
                dx=np.abs(sides-center)-[.024,.020]
                loss=np.abs(np.max(dx,axis=1))
            else:
                # Robust known-radius fit. Candidate centers point away from the camera on the visible flank.
                med=np.median(sides,axis=0)
                angles=np.linspace(-1.35,1.35,13)
                candidates=med+radial*np.column_stack((np.cos(angles),np.sin(angles)))
                if self.center is not None:
                    candidates=np.vstack((candidates,self.center))
                residual=abs(np.linalg.norm(candidates[:,None]-sides,axis=2)-radial)
                center=candidates[np.argmin(np.minimum(residual,.008).mean(axis=1))].copy()
                for _ in range(6):
                    d=center-sides
                    length=np.maximum(np.linalg.norm(d,axis=1),1e-7)
                    res=length-radial
                    weights=1/np.maximum(1,abs(res)/.0025)
                    jac=d/length[:,None]
                    delta=np.linalg.solve((jac.T*weights)@jac+.25*np.eye(2),(jac.T*weights)@res)
                    center-=np.clip(delta,-.006,.006)
                loss=abs(np.linalg.norm(center-sides,axis=1)-radial)
            votes=int(np.sum(loss<.006))
            quality=votes*(.5+.5*min(1,np.ptp(p[:,2])/.055))
            if best is None or quality>best[0]:
                best=(quality,center,h,votes,float(np.quantile(loss,.75)))
        if best is None:
            return
        _,center,h,votes,residual=best
        shift=None if self.center is None else float(np.linalg.norm(center-self.center))
        self.pose_spread=shift
        self.height=float(h)
        self.radius=radial
        q=np.rint((np.clip(center,LOW[:2]+radial,HIGH[:2]-radial)-LOW[:2])*8/CELL).astype(int)
        self.center=LOW[:2]+q*CELL/8
        self.family_version+=1
        self._rows,self._unique,self._inverse,self._starts,self._counts,self._kin=_geometry(*q)
        self.points_seen=votes
        # A low-residual consensus can form after a new, previously occluded target becomes visible.
        self.locked=(len(self.frames)>=2 and votes>=7 and residual<=.010 and
                     (shift is None or shift<=.010 or (len(self.frames)>=3 and shift<=.020)))

    def update(self,depth,seg,pose):
        start=time.perf_counter()
        last_locked=self.locked
        if pose.view in self.visited:
            return
        filtered=clean_surfaces(depth,seg) if self.tier else median_mask(seg)
        self.calls+=1
        current=float(np.mean(filtered[seg>=OBSTACLE]!=seg[seg>=OBSTACLE])) if (seg>=OBSTACLE).any() else 0.
        super().update(depth,filtered,pose)
        if self.tier:
            self.accumulate(depth,seg,filtered,pose,current,last_locked)
        self._eval=self._gains=self._attribution=None
        self.evaluation()
        self.view_ms+=1000*(time.perf_counter()-start)

    def accumulate(self,depth,raw,seg,pose,speckle,eligible):
        flat=depth.ravel()
        labels=seg.ravel()
        pix=np.flatnonzero(np.isfinite(flat)&(labels>=OBSTACLE))
        pts=np.asarray(pose.origin)+rays(pose)[pix]*flat[pix,None]
        coords=np.floor((pts-LOW)/CELL).astype(int)
        keep=((coords>=0)&(coords<SHAPE)).all(1)
        pts,coords,pix=pts[keep],coords[keep],pix[keep]
        idx=np.ravel_multi_index(coords.T,SHAPE)
        total=np.bincount(idx,minlength=N)
        obs=labels[pix]==OBSTACLE
        count=np.bincount(idx,weights=obs,minlength=N)
        new=np.where(count*2>total,1,2).astype(np.uint8)
        shared=(total>0)&(self.known!=0)&(count*2!=total)
        # Stored labels come only from another camera in this disturbance epoch.
        disagreement=int(np.sum(self.known[shared]!=new[shared]))
        self.bad+=disagreement
        self.shared+=int(shared.sum())
        curr_x=self.bad/max(1,self.shared)
        # Bet chosen from previous frames. Current observations may withhold a decision.
        risk=(self.prev_speckle>.026 or self.qx>.045 or self.shared-int(shared.sum())<5)
        self.qx=curr_x
        self.qs=speckle
        self.risky=risk or speckle>.026 or curr_x>.045
        self.prev_speckle=.5*self.prev_speckle+.5*speckle
        self.known[(total>0)&(count*2!=total)]=new[(total>0)&(count*2!=total)]
        if not eligible or self.center is None:
            return
        # A small eroded target envelope suppresses self-occlusion on its own depth surface.
        delta=pts[:,:2]-self.center
        inside=(np.max(abs(delta)/[.024,.020],axis=1)<=1.06 if self.sku=='carton' else
                np.linalg.norm(delta,axis=1)<=self.radius+.002)
        obs &= ~(inside & (pts[:,2]<=self.height+.007))
        good=inside_sweeps(pts[obs],self.center,.0014)
        vox=idx[obs]
        row,pixel=np.nonzero(good)
        x=np.zeros(K,bool)
        if len(row):
            # A 22 mm spatial bin must carry multiple depth-consistent supported pixels.
            coarse=np.floor((pts[obs]-LOW)/.022).astype(int)
            ids=np.unique(coarse,axis=0,return_inverse=True)[1]
            nb=ids.max()+1
            counts=np.bincount(row*nb+ids[pixel],minlength=K*nb).reshape(K,nb)
            x=counts.max(axis=1)>=self.s.support
            for j in np.flatnonzero(x):
                picks=vox[good[j] & (ids==counts[j].argmax())]
                sites=set(map(tuple,coarse[good[j]][counts[j,ids[good[j]]]>=self.s.support].tolist()))
                prior=self.seen_sites[j]
                if self.persist[j]<2:
                    adjacent=any((a+u,b+v,c+w) in prior for a,b,c in sites
                                 for u in (-1,0,1) for v in (-1,0,1) for w in (-1,0,1))
                    self.persist[j]=2 if adjacent else 1
                prior.update(sites)
                self.last_sites[j]=(list(picks[:3])+[-1]*3)[:3]
        # Bet on the full corridor-wide event. No within-view independence is assumed.
        beta=min(.90,self.s.p0*3.5) if risk else .90
        # Predictable choices include the opportunity to abstain BEFORE seeing any pixels.
        # A binary miss takes its full loss. Empty views cannot be discarded retroactively.
        before=self.e>=np.log(1/ALPHA)
        gain=np.log(np.where(x,beta/self.s.p0,(1-beta)/(1-self.s.p0)))
        self.e+=np.minimum(gain,np.log(3.5)) if self.risky else gain
        self.hits+=x
        # Independent decision gate: current ray-clearance revokes stale spatial support.
        ray,vox,far=traversal(pose)
        free=np.zeros(N,bool)
        finite=np.isfinite(flat)
        limit=np.where(finite,flat-.006,-np.inf)
        free[vox[far<limit[ray]]]=True
        free[total>0]=False
        past=self.last_sites>=0
        healed=(~x)&past.any(1)&np.all(~past|free[np.maximum(self.last_sites,0)],axis=1)
        self.hits[healed]=0
        self.persist[healed]=0
        for j in np.flatnonzero(healed):self.seen_sites[j].clear()
        self.heals+=int(np.sum(before & ((self.e<np.log(1/ALPHA))|healed)))
        self.audit.append((int(pose.view),self.center.copy(),x.copy(),risk))

    def blocker_attribution(self):
        if self._attribution is not None:return self._attribution
        attr=super().blocker_attribution()
        if not self.tier or self.center is None:return attr
        from layer1_baselines import observed_clusters
        groups=observed_clusters(self)
        candidates=[]
        for g in groups:
            xy=np.median(g[:,:2],axis=0)
            if np.linalg.norm(xy-self.center)<self.radius*.82:continue
            hit=inside_sweeps(g,self.center,-.001).any(1)&self._kin
            if not hit.any():continue
            candidates.append((float(hit.sum()/(.05+np.linalg.norm(xy-self.center))),xy,hit))
        if candidates:
            _,xy,hit=max(candidates,key=lambda x:x[0])
            self._attribution=dict(centroid=np.r_[xy,.025],direction=np.array([0.,1. if xy[1]>=self.center[1] else -1.]),
                    unlockable_corridors=int(hit.sum()),single_push_count=int(hit.sum()),minimum_set=(),blocking_clusters={})
        elif attr is not None:
            attr["centroid"]=np.r_[attr["centroid"][:2],.025]
        return self._attribution

    def evaluation(self):
        if self._eval is not None:
            return self._eval
        base=super().evaluation()
        if self.center is None:
            return base
        if not self.tier:
            if self.locked:
                return base
            self._eval=Evaluation(np.zeros(K,bool),base.valid.copy(),np.zeros(K,bool),base.valid,
                                  base.unknown,base.occupied,base.survival)
            return self._eval
        valid=base.valid
        blk=valid & self.locked & (self.e>=np.log(1/ALPHA)) & (self.persist>= (2 if self.risky else 1))
        frac=base.unknown/self._counts
        # Denoised coverage and contested-voxel count define a feasibility decision score.
        # A new product e-process is used only for blockage. This score is not a probability bound.
        survival=np.exp(-3*frac-.032*base.occupied-.22*(self.hits>0))*valid
        cert=valid & ~blk & self.locked & (frac<=self.s.miss_fraction) & (survival>=.90) & (self.hits==0)
        self._eval=Evaluation(cert,valid&~(cert|blk),blk,valid,base.unknown,base.occupied,survival)
        return self._eval
