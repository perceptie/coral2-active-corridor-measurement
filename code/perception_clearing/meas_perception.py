"""Measurement PERC_DIR. Observation-only benchmark controller with instance-local thresholds.

Add this directory to sys.path, then import meas_perception. The default
build_belief(config, sku="mug", enable_dag=True) and build_policy(protocol="B")
preserve the frozen benchmark interface. The optional alpha_cert argument changes
only the LR threshold. Trial telemetry contains no simulator geometry.
"""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
EXPLORE = WORKSPACE / 'coral2_code' / 'explore_scripts'
PHASE1 = WORKSPACE / 'phase1_code'
FROZEN = WORKSPACE / 'coral2_code' / 'exp_perc_dag'
for directory in (PHASE1, PHASE1/'experiments', EXPLORE/'perception_clearing',
                  EXPLORE/'perception_clearing', FROZEN):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from coral.config import LOW, HIGH, CELL, SHAPE, OBSTACLE, TARGET
from coral.raycast_sensor import rays
from coral.corridor_belief import CorridorBelief, Evaluation, _geometry, N, K
from belief import clean_surfaces
from components import components
from v2 import RobustBelief, GRID, ALPHA
from dag import DAGBelief, DAGPolicy
from layer1_baselines import Policy
from staged_planner import StagedPlanner


def frozen_config():
    path = FROZEN/'frozen_config.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != (FROZEN/'frozen_config.sha256').read_text().split()[0]:
        raise ValueError('Frozen configuration checksum mismatch')
    return json.loads(raw)['thresholds']


class Coral2Belief(StagedPlanner, DAGBelief):
    def __init__(self, config, thresholds, sku='mug', enable_dag=True, *,
                 alpha_cert=ALPHA, always_robust=False, use_lr=True):
        if not 0 < alpha_cert < 1:
            raise ValueError('alpha_cert must lie in (0,1)')
        self.alpha_cert = float(alpha_cert)
        self.always_robust = always_robust
        self.use_lr = use_lr
        self.thresholds = dict(thresholds)
        self.enable_dag = enable_dag
        self.dep_searches = 0
        self.dep_ms = []
        super().__init__(config, GRID[0], True, sku)

    def epoch(self):
        super().epoch()
        self.alarmed = self.always_robust
        self.last_trial = None
        self.clean_history = []
        self.disagree = self.overlap = 0
        self.world_class = np.zeros(N, np.uint8)
        self.prior_hits = np.zeros(N, bool)
        self.confirmed = np.zeros(N, bool)
        self.guard_log = np.zeros(K)
        self.site_log = np.zeros(N)
        self.jump = 0.
        self.current_speckle = 0.

    def _switch_to_guard(self):
        if self.alarmed:
            return
        self.alarmed = True
        self.locked = False
        self.center = None
        self._kin = np.zeros(K, bool)
        self.frames = []
        self._points = []
        # Reconstruct the robust registration history using distinct past views.
        for frame in self.clean_history:
            RobustBelief._fit_target(self, frame)
        self.clean_history.clear()

    def _fit_target(self, pts):
        if self.alarmed:
            RobustBelief._fit_target(self, pts)
            return
        prior = None if self.center is None else self.center.copy()
        if not len(pts):
            self.clean_history.append(pts)
            return
        grid = np.floor((pts-LOW)/.014).astype(int)
        dims = tuple(np.ceil((HIGH-LOW)/.014).astype(int)+1)
        usable = ((grid>=0)&(grid<dims)).all(1)
        if not usable.any():
            self.clean_history.append(pts)
            return
        labels = components(grid[usable], dims)
        largest = pts[usable][labels == np.bincount(labels).argmax()]
        # Trim distant returns within the dominant connected surface using a
        # median/MAD radius. Keep tiny visible fragments intact.
        xy = largest[:,:2]
        med = np.median(xy, axis=0)
        dist = np.linalg.norm(xy-med,axis=1)
        mad = np.median(abs(dist-np.median(dist)))
        trimmed = largest[dist <= np.median(dist)+max(.012,4.5*mad)]
        CorridorBelief._fit_target(self, trimmed)
        if self.sku == 'mug':
            # Each observed flank point votes for a center one radius inward.
            # Take their coordinate median over the accumulated side views.
            cloud=np.concatenate(self._points)
            side=cloud[cloud[:,2]<self.height-.004,:2]
            if len(side)>=3:
                direction=self.center-side
                norm=np.maximum(np.linalg.norm(direction,axis=1),1e-8)
                votes=side+self.radius*direction/norm[:,None]
                center=np.median(votes,axis=0)
                q=np.rint((np.clip(center,LOW[:2]+self.radius,HIGH[:2]-self.radius)-LOW[:2])*8/CELL).astype(int)
                self.center=LOW[:2]+q*CELL/8
                self._rows,self._unique,self._inverse,self._starts,self._counts,self._kin=_geometry(*q)
        if self.sku != 'mug':
            # From the retained surface use the known SKU half-width to register
            # an upright carton or a slender bottle even with a partial flank.
            cloud = np.concatenate(self._points)
            h = np.quantile(cloud[:,2],.96)
            sides = cloud[cloud[:,2] < h-.004,:2]
            if len(sides) < 3:
                sides = cloud[:,:2]
            if self.sku == 'carton':
                center = np.array([np.quantile(sides[:,0],.08)+.024,np.median(sides[:,1])])
                radius=.024
            else:
                radius=.019
                center=np.median(sides,axis=0)+[radius,0.] if prior is None else prior.copy()
                for _ in range(6):
                    diff=center-sides
                    norm=np.maximum(np.linalg.norm(diff,axis=1),1e-8)
                    jac=diff/norm[:,None]
                    res=norm-radius
                    w=1/np.maximum(1,abs(res)/.004)
                    center-=np.clip(np.linalg.solve((jac.T*w)@jac+.15*np.eye(2),(jac.T*w)@res),-.006,.006)
            q=np.rint((np.clip(center,LOW[:2]+radius,HIGH[:2]-radius)-LOW[:2])*8/CELL).astype(int)
            self.center=LOW[:2]+q*CELL/8
            self._rows,self._unique,self._inverse,self._starts,self._counts,self._kin=_geometry(*q)
            self.radius=radius
        self.jump = 0. if prior is None else float(np.linalg.norm(self.center-prior))
        if self.jump > self.thresholds['jump_m']:
            self._switch_to_guard()
            RobustBelief._fit_target(self, pts)
            return
        self.clean_history.append(pts)
        self.locked = True

    def update(self, depth, seg, pose):
        if pose.view in self.visited:
            return
        start = time.perf_counter_ns()
        was_locked = self.alarmed and self.locked
        self.last_trial = None
        clean = clean_surfaces(depth, seg)
        obj = seg >= OBSTACLE
        self.current_speckle = float(np.mean(seg[obj]!=clean[obj])) if obj.any() else 0.
        pix=np.flatnonzero((clean.ravel()>=OBSTACLE)&np.isfinite(depth.ravel()))
        xyz=np.asarray(pose.origin)+rays(pose)[pix]*depth.ravel()[pix,None]
        grid=np.floor((xyz-LOW)/CELL).astype(int)
        keep=((grid>=0)&(grid<SHAPE)).all(1)
        grid,xyz,pix=grid[keep],xyz[keep],pix[keep]
        ids=np.ravel_multi_index(grid.T,SHAPE)
        obstacle=clean.ravel()[pix]==OBSTACLE
        self.cloud.append(xyz[obstacle])
        counts=np.bincount(ids,minlength=N)
        ob=np.bincount(ids[obstacle],minlength=N)
        classified=(counts>0)&(2*ob!=counts)
        kind=np.where(2*ob>counts,1,2)
        overlap=classified & (self.world_class!=0)
        self.disagree+=int(np.sum(self.world_class[overlap]!=kind[overlap]))
        self.overlap+=int(overlap.sum())
        self.qx=self.disagree/max(1,self.overlap)
        self.world_class[classified]=kind[classified]
        if (self.current_speckle>self.thresholds['speckle'] or
                (self.overlap>=5 and self.qx>self.thresholds['xview'])):
            self._switch_to_guard()
        anchored_before=self.alarmed and self.locked
        CorridorBelief.update(self,depth,clean,pose)
        now=ob>=2
        if self.thresholds.get('site_guard'):
            # Each fixed world cell starts after discovery. The next camera
            # supplies a distinct trial regardless of the estimated SKU pose.
            # This permits a pre-registration frame to nominate a witness.
            live=self.prior_hits & (self.site_log < np.log(1/self.alpha_cert))
            self.site_log[live]+=np.where(now[live],np.log(.9/self.s.p0),
                                         np.log(.1/(1-self.s.p0)))
            self.confirmed |= self.site_log>=np.log(1/self.alpha_cert)
        if self.alarmed and anchored_before:
            # A prior supported world cell is a predictable opportunity. One
            # update per previously unvisited camera. Registration views may
            # nominate cells but do not contribute a likelihood-ratio update.
            shared=now & self.prior_hits
            def corridor_any(mask):
                return np.logical_or.reduceat(mask[self._unique][self._inverse],self._starts)
            live=corridor_any(self.prior_hits) & (self.guard_log<np.log(1/self.alpha_cert))
            hit = corridor_any(shared)
            self.last_trial = (live.copy(), hit, bool(was_locked))
            self.guard_log[live]+=np.where(hit[live],np.log(.9/self.s.p0),
                                          np.log(.1/(1-self.s.p0)))
            self.confirmed |= shared
        self.prior_hits |= now
        self.prior_hits[self.free]=False
        self.confirmed[self.free]=False
        if self.thresholds.get('site_guard'):
            self.site_log[self.free]=0.
        self._eval=self._gains=self._attribution=None
        self.evaluation()
        self.view_ms+=(time.perf_counter_ns()-start)/1e6

    def evaluation(self):
        if self._eval is not None:
            return self._eval
        base=CorridorBelief.evaluation(self)
        if self.center is None or not self.alarmed:
            return base
        cert=base.cert & self.locked
        witnesses=self.confirmed & (self.labels==OBSTACLE)
        hit=np.logical_or.reduceat(witnesses[self._unique][self._inverse],self._starts)
        if self.thresholds.get('site_guard'):
            supported=(self.site_log>=np.log(1/self.alpha_cert)) & witnesses
            hit=np.logical_or.reduceat(supported[self._unique][self._inverse],self._starts)
            blk=base.blk & self.locked & hit
        else:
            blk=base.blk & self.locked & hit
            if self.use_lr:
                blk &= self.guard_log>=np.log(1/self.alpha_cert)
        self._eval=Evaluation(cert,base.valid & ~(cert|blk),blk,base.valid,
                              base.unknown,base.occupied,base.survival)
        return self._eval


def build_belief(config, sku='mug', enable_dag=True, *, alpha_cert=ALPHA):
    return Coral2Belief(config, frozen_config(), sku, enable_dag, alpha_cert=alpha_cert)


def build_policy(protocol='B'):
    if protocol not in ('A','B'):
        raise ValueError('protocol must be A or B')
    return DAGPolicy() if protocol == 'B' else Policy('coral','A')

