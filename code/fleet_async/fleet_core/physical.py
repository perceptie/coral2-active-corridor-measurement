"""Lossless per-slot action-prefix memoization; no fleet state belongs to a node."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from coral.config import MISS, OBSTACLE
from coral.corridor_belief import _visibility_graph, N
from marl.env_wrapper import Bay, scene_template

ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT.parent / 'phase1_code'
NODES = {}

@lru_cache(maxsize=1536)
def template(regime, seed, clutter):
    return scene_template(regime, seed, clutter, str(ROOT/'scenes'))

def components(b, e):
    local = b.view_gains()[:,0].copy()
    spectra = np.zeros((13,2), np.float32)
    ids = np.flatnonzero(e.amb)
    if len(ids) and b.center is not None:
        inside, shadows = _visibility_graph(b.cfg.height,b.cfg.width,b.cfg.hfov)
        visible = np.empty(13*N+1,bool)
        views = visible[:-1].reshape(13,N)
        np.logical_and(inside,b.unknown,out=views)
        visible[shadows[b.labels!=MISS]] = False
        # d = multiplicity, softened certification channel is normalized to
        # equal total corridor mass, retaining preferential near-witness weight.
        near = 1./(1.+e.unknown[ids])
        near /= near.mean()
        weights = np.zeros((N,2),np.float32)
        for j,w in zip(ids,near):
            weights[b._rows[j],0] += 1./len(ids)
            weights[b._rows[j],1] += w/len(ids)
        p = 1./(1.+np.exp(-b.log_odds))
        weights[:,0] *= p
        weights[:,1] *= 1.-p
        spectra = views.astype(np.float32)@weights
    return local,spectra

def physical_step(real, token):
    if token>=0:
        # Bay.primitive uses gains_cached solely to select the nominated view.
        # The observation invalidates this private override immediately.
        selected = np.zeros((13,3),np.float32)
        selected[token,0]=1.
        real._cached_gains=selected
    reward,info=real.primitive(0 if token>=0 else -token,'cdg','attr')
    if real.clears==0:
        real.ever_closed |= real.eval_cached().closed
    return float(reward),info

def describe(real):
    e=real.eval_cached()
    real.ever_closed |= real.clears==0 and e.closed
    b=real.belief
    local,spectra=components(b,e)
    return SimpleNamespace(features=real.features(), raw=real.action_mask(False)[:3],
        cert=e.cert.any(), closed=e.closed, blk=int(e.blk.sum()), survival=e.max_survival,
        min_unknown=int(e.unknown[e.amb].min()) if e.amb.any() else 0,
        seen_blocker=bool(np.any(b.labels==OBSTACLE)), local=local,spectra=spectra,
        views=real.views, clears=real.clears, status=real.status,
        unchanged_grasp_failure=real.unchanged_grasp_failure,last_view_wasted=real.last_view_wasted,
        diagnostic=real.diagnostics())

class Slot:
    def __init__(self,cfg,key):
        self.cfg,self.key,self.path,self.real=cfg,key,(),None
        self.weights=None
        self._scene=SimpleNamespace(regime=key[0])  # simulator accounting only
        self.view_change=0
        self.last_view=None
        if (key,()) not in NODES:
            self.restore()
            NODES[key,()]=describe(self.real),0.,{}
        self.load()

    def restore(self):
        regime,seed,clutter,sensor=self.key
        self.real=Bay(self.cfg)
        self.real.initialize(template(regime,seed,clutter),sensor)
        self.real.ever_closed |= self.real.eval_cached().closed
        for token in self.path:
            physical_step(self.real,token)

    def load(self):
        self.node=self_node=NODES[self.key,self.path][0]
        self.status=self_node.status
        self.views,self.clears=self_node.views,self_node.clears
        self.disturbance=self_node.diagnostic['disturbance']
        self.unchanged_grasp_failure=self_node.unchanged_grasp_failure
        self.last_view_wasted=self_node.last_view_wasted
        self.ever_closed=self_node.diagnostic['ever_closed']
        self.e=SimpleNamespace(cert=np.array([self_node.cert]),closed=self_node.closed,
                               blk=np.array([self_node.blk]),max_survival=self_node.survival)

    def eval_cached(self):
        return self.e

    def action_mask(self,safe=False):
        return self.node.raw.copy()

    def features(self):
        return self.node.features

    def diagnostics(self):
        return dict(self.node.diagnostic,status=self.status,ever_closed=self.ever_closed)

    def primitive(self,k,view_selector,clear_selector,raw_grasp=False):
        token=-k
        if k==0:
            local=self.node.local
            ref=int(local.argmax())
            token=ref
            if self.weights is not None:
                utility=self.node.spectra@self.weights + .20*local
                token=int(utility.argmax())
            self.view_change+=int(token!=ref)
            self.last_view=token
        new_path=self.path+(token,)
        lookup=(self.key,new_path)
        if lookup not in NODES:
            if self.real is None:
                self.restore()
            reward,info=physical_step(self.real,token)
            NODES[lookup]=describe(self.real),reward,info
        else:
            self.real=None
        self.path=new_path
        self.load()
        _,reward,info=NODES[lookup]
        return reward,dict(info)
