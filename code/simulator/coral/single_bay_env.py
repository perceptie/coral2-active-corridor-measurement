"""Gym-style single-bay interface. Actions are dicts with an 'action' key."""
import numpy as np

from .config import GRASPS,SimConfig
from .corridor_belief import CorridorBelief
from .scene_3d import generate_scene
from .raycast_sensor import render
from .physics_push_grasp import execute_grasp,execute_clear

ACTIONS = ("observe","clear","grasp","abort")

class SingleBayEnv:
    def __init__(self,config=SimConfig(),mode="observe_clear_grasp"):
        if mode not in ("observe_or_abort","observe_clear_grasp"):
            raise ValueError("unsupported mode")
        self.config,self.mode = config,mode
        self.belief = None

    def reset(self,*,seed=None,options=None):
        options = options or {}
        self.rng = np.random.default_rng(seed)
        regime = options.get("regime")
        if regime is None:
            regime = self.rng.choice(list("DVB"),p=options.get("mix",(.25,.35,.40)))
        scene_seed = int(self.rng.integers(2**31)) if seed is None else int(seed)
        self._scene = generate_scene(regime,scene_seed,options.get("clutter_count"))
        self.belief = CorridorBelief(self.config)
        self.elapsed = 0.
        self.views = self.clears = self.grasps = self.wasted_views = 0
        self.disturbance = 0.
        self.status = "active"
        self.events = []
        self._observe(0)
        return self.observation(),{}

    def _observe(self,view):
        self.frame_current = True
        self.last_frame = render(self._scene,view,self.config,self.rng)
        self.belief.update(*self.last_frame)
        self.views += 1

    def features(self):
        b = self.belief
        e = b.evaluation()
        denom = max(1,int(e.valid.sum())) if e.valid.any() else len(GRASPS)
        frac = (e.unknown[e.amb]/np.maximum(1,b._counts[e.amb])
                if b.center is not None and e.amb.any() else np.array([1.]))
        gains = b.view_gains()[:,0]
        attr = b.blocker_attribution() if e.closed else None
        return np.array([e.cert.sum()/denom,e.amb.sum()/denom,e.blk.sum()/denom,
                         frac.min(),max(0.,gains.max()),e.closed,
                         attr["unlockable_corridors"]/denom if attr else 0.,
                         self.views,self.clears,self.config.bay_budget-self.elapsed,
                         self.status=="active",self.status=="retrieved"],dtype=np.float32)

    def observation(self):
        e = self.belief.evaluation()
        depth,seg,pose = self.last_frame
        return dict(depth=depth.copy(),segmentation=seg.copy(),camera_pose=pose,
                    features=self.features(),frame_current=self.frame_current,valid_corridors=e.valid.copy(),
                    certified=e.cert.copy(),ambiguous=e.amb.copy(),
                    blocked=e.blk.copy(),view_gains=self.belief.view_gains().copy(),
                    visited=np.array([i in self.belief.visited for i in range(13)]),
                    action_mask=self.action_mask())

    def action_mask(self,safe=True):
        e = self.belief.evaluation()
        cfg = self.config
        remaining = cfg.bay_budget-self.elapsed
        return (np.array([self.views<cfg.max_views and len(self.belief.visited)<13 and
                           (not e.closed or not safe) and remaining>=cfg.view_time,
                          self.mode=="observe_clear_grasp" and remaining>=cfg.clear_time,
                          (e.cert.any() if safe else self.belief.center is not None)
                           and remaining>=cfg.grasp_time,True]) & (self.status=="active"))

    def step(self,action):
        if self.status!="active":
            raise RuntimeError("episode has ended")
        if isinstance(action,str):
            action = {"action":action}
        kind = action["action"]
        b,cfg = self.belief,self.config
        info = {"action":kind}
        cost = {"observe":cfg.view_time,"clear":cfg.clear_time,"grasp":cfg.grasp_time,"abort":0.}[kind]
        if self.elapsed+cost>cfg.bay_budget:
            self.elapsed,self.status = cfg.bay_budget,"budget"
            return self.observation(),-1.,False,True,{"reason":"budget"}
        if kind=="abort":
            self.status = "aborted"
        elif kind=="observe":
            if self.views>=cfg.max_views or len(b.visited)>=13:
                raise ValueError("view budget exhausted")
            view = int(action["view"]) if "view" in action else int(np.argmax(b.view_gains()[:,0]))
            if view in b.visited or not 0<=view<13:
                raise ValueError("choose an unvisited viewpoint")
            old = b.evaluation()
            self._observe(view)
            new = b.evaluation()
            wasted = bool(np.array_equal(old.cert,new.cert) and np.array_equal(old.blk,new.blk)
                          and np.array_equal(old.unknown,new.unknown))
            self.wasted_views += int(wasted)
            info.update(view=view,wasted=wasted)
        elif kind=="clear":
            if self.mode!="observe_clear_grasp":
                raise ValueError("clearing disabled in observe_or_abort mode")
            attr = b.blocker_attribution()
            if "position" in action and "direction" in action:
                pos,direction = action["position"],action["direction"]
            elif attr:
                pos,direction = attr["centroid"],attr["direction"]
            else:
                from .corridor_belief import XYZ
                from .config import OBSTACLE
                pts = XYZ[b.labels==OBSTACLE]
                if not len(pts):
                    pts = XYZ[b.scores[OBSTACLE-1]>0]
                if not len(pts):
                    info["reason"] = "no_observed_blocker"
                    pos,direction = None,None
                else:
                    pos = pts[np.argmin(pts[:,0])]
                    direction = (0.,1. if pos[1]>=0 else -1.)
            if pos is not None:
                displaced,disturbed,_,_,disturbance = execute_clear(self._scene,pos,direction,cfg,
                                                                  belief=b,measure_gt=False)
                self.disturbance += disturbance
                self.frame_current = bool(b.visited)
                # Only actuator success/failure is public. Counts and object
                # identities stay in simulator-side evaluation diagnostics.
                info["contact"] = displaced>0
                if self._scene.target.tipped:
                    self.status = "target_tipped"
                elif any(body.tipped for body in self._scene.clutter):
                    self.status = "unstable_contact"
            self.clears += 1
        else:
            e = b.evaluation()
            if "corridor" in action:
                i = int(action["corridor"])
            elif e.cert.any():
                i = int(np.flatnonzero(e.cert)[0])
            else:
                i = int(np.argmax(e.survival))
            if b.center is None:
                success,reason,energy = False,"unlocalized",0.
            else:
                success,reason,_,energy = execute_grasp(self._scene,b.pose(i),cfg)
            self.grasps += 1
            info.update(success=success,reason=reason,collision_energy=energy)
            if success:
                self.status = "retrieved"
        self.elapsed += cost
        if self.status=="active" and self.elapsed>=cfg.bay_budget:
            self.status = "budget"
        self.events.append(dict(info,elapsed=self.elapsed))
        reward = (10. if self.status=="retrieved" else 0.)-.1*cost
        if kind=="clear":
            reward -= .5
        if self.status in ("aborted","target_tipped","unstable_contact","budget"):
            reward -= 1
        return self.observation(),reward,self.status not in ("active","budget"),self.status=="budget",info

    def diagnostics(self):
        """Privileged evaluator endpoint. Never included in policy observations."""
        return dict(regime=self._scene.regime,status=self.status,elapsed=self.elapsed,views=self.views,
                    wasted_views=self.wasted_views,clears=self.clears,grasps=self.grasps,
                    disturbance=self.disturbance)
