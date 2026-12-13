"""Simulator-owned metric shelf and deterministic controlled scene construction."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from .config import HIGH, LOW, WALL_THICKNESS

def _project(axes, vector):
    # Materialize the two products before the addition on every architecture.
    products = axes * vector
    return products[:, 0] + products[:, 1]

def _support(axes, body_axes, body):
    products = axes[:, None, :] * body_axes[None, :, :]
    overlap = abs(products[:, :, 0] + products[:, :, 1])
    return _project(overlap, [body.hx, body.hy])

@dataclass
class Body:
    """Upright cylinder or unrotated box. hx/hy are footprint half extents."""
    kind: str
    x: float
    y: float
    hx: float
    hy: float
    h: float
    bottom: float = 0.
    tipped: bool = False
    yaw: float = 0.

    def axes(self):
        c,s = math.cos(self.yaw),math.sin(self.yaw)
        return np.array([[c,s],[-s,c]])

    def half_bounds(self):
        if self.kind=="cylinder" or self.yaw==0.:
            return np.array([self.hx,self.hy])
        return _project(abs(self.axes()).T, [self.hx, self.hy])

    @property
    def center(self):
        return np.array([self.x, self.y])

    def copy(self):
        return Body(**vars(self))

@dataclass
class Scene:
    target: Body
    clutter: list
    regime: str = ""
    retrieved: bool = False

    def copy(self):
        return Scene(self.target.copy(), [b.copy() for b in self.clutter],
                     self.regime, self.retrieved)

def _walls():
    t = WALL_THICKNESS
    return tuple((np.array(lo), np.array(hi)) for lo, hi in (
        ((.36, -.18-t, -t), (.36+t, .18+t, .27+t)),
        ((0, -.18-t, -t), (.36, -.18, .27+t)),
        ((0, .18, -t), (.36, .18+t, .27+t)),
        ((0, -.18, -t), (.36, .18, 0)),
        ((0, -.18, .27), (.36, .18, .27+t))))

WALLS = _walls()

def contact(a, b):
    """Signed penetration and normal from a toward b, for positive z overlap."""
    if min(a.bottom+a.h, b.bottom+b.h) <= max(a.bottom, b.bottom):
        return -math.inf, np.zeros(2)
    delta = b.center-a.center
    if a.kind == b.kind == "box":
        axes_a,axes_b = a.axes(),b.axes()
        axes = np.vstack((axes_a,axes_b))
        offset = _project(axes, delta)
        overlap = (_support(axes, axes_a, a) + _support(axes, axes_b, b)-abs(offset))
        axis = int(np.argmin(overlap))
        return overlap[axis],axes[axis]*(1 if offset[axis]>=0 else -1)
    if a.kind == b.kind == "cylinder":
        dist = math.hypot(*delta)
        return a.hx+b.hx-dist, delta/dist if dist else np.array([1., 0.])
    if b.kind == "box":
        depth, normal = contact(b, a)
        return depth, -normal
    half = np.array([a.hx, a.hy])
    axes = a.axes()
    delta = _project(axes, delta)
    outside = delta - np.clip(delta, -half, half)
    distance = math.hypot(*outside)
    if distance > 1e-12:
        return b.hx-distance, _project(axes.T, outside)/distance
    gaps = half-abs(delta)
    axis = int(np.argmin(gaps))
    normal = np.zeros(2)
    normal[axis] = 1 if delta[axis] >= 0 else -1
    return b.hx+gaps[axis], _project(axes.T, normal)

def valid(scene, tolerance=1e-9):
    bodies = [scene.target, *scene.clutter]
    for i, b in enumerate(bodies):
        half = b.half_bounds()
        if (np.any(b.center-half < LOW[:2]-tolerance) or
            np.any(b.center+half > HIGH[:2]+tolerance) or
            b.bottom < -tolerance or b.bottom+b.h > HIGH[2]+tolerance or
            any(contact(b, q)[0] > tolerance for q in bodies[:i])):
            return False
    return True

def _candidate(regime, rng, count):
    x = rng.uniform(.185, .215)
    y = rng.uniform(-.008, .008)
    r = rng.uniform(.028, .032)
    height = rng.uniform(.098, .123)
    target = Body("cylinder", x, y, r, r, height)
    side = rng.choice((-1., 1.))
    # The two foreground silhouettes and the target are paired across V/B.
    # The second object's depth and lateral position control the open flank.
    front = Body("box", rng.uniform(.033,.051), y+side*rng.uniform(.009,.021),
                 rng.uniform(.013,.018), rng.uniform(.022,.0275), rng.uniform(.136,.18))
    bx = x-rng.uniform(.057,.073)
    # The cylinder lies in the frontal box's shadow. V moves it behind
    # the target on the same optical ray; B places it near the contact zone.
    by = front.y*(bx+.28)/(front.x+.28)
    radius = rng.uniform(.025,.028)
    flank = Body("cylinder", bx,by,radius,radius,rng.uniform(.084,.105))
    if regime == "V":
        flank.x = x+.088
        flank.y *= (flank.x+.28)/(bx+.28)
    if regime == "D":
        front.x,front.y = .26,y+side*.095
        flank.x,flank.y = .28,y-side*.088
    scene = Scene(target,[front,flank],regime)
    for _ in range(count-2):
        for _ in range(100):
            kind = rng.choice(("cylinder","box"))
            hx = rng.uniform(.025,.031) if kind=="cylinder" else rng.uniform(.014,.0275)
            hy = hx if kind == "cylinder" else rng.uniform(.016,.0275)
            b = Body(kind, rng.uniform(.245,.355-hx), rng.uniform(-.178+hy,.178-hy),
                     hx, hy, rng.uniform(.08,.205))
            scene.clutter.append(b)
            if valid(scene):
                break
            scene.clutter.pop()
        else:
            return None
    return scene if valid(scene) else None

def generate_scene(regime="D", seed=0, clutter_count=None):
    """Return a fresh mutable copy. V and B are jointly accepted for a seed."""
    if regime not in ("D","V","B"):
        raise ValueError("regime must be D, V or B")
    count = int(np.random.default_rng(seed).integers(2,6)) if clutter_count is None else int(clutter_count)
    if not 2 <= count <= 8:
        raise ValueError("clutter_count must be between 2 and 8")
    scenes = _verified("D" if regime=="D" else "VB", int(seed), count)
    return scenes[regime].copy()

@lru_cache(maxsize=512)
def _verified(group, seed, count):
    # These checks are offline scene construction, never an environment observation.
    from .physics_push_grasp import feasible_corridors, unlocking_push
    from .corridor_belief import CorridorBelief
    from .raycast_sensor import render, frontal_visibility
    from .config import SimConfig
    cfg = SimConfig(noise_scale=0.)
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        trial = int(rng.integers(2**63))
        regimes = ("D",) if group=="D" else ("V","B")
        scenes = {r:_candidate(r,np.random.default_rng(trial),count) for r in regimes}
        if any(s is None for s in scenes.values()):
            continue
        s = scenes[regimes[0]]
        feasible = feasible_corridors(s)
        if not feasible.any():
            continue
        if group=="VB":
            from .config import GRASPS
            if any(ok and g[0]==0 for ok,g in zip(feasible,GRASPS)):
                continue
        if group=="VB":
            b = scenes["B"]
            if feasible_corridors(b).any():
                continue
            ratios = [frontal_visibility(scene,cfg) for scene in (s,b)]
            if min(ratios)<.10 or max(ratios)>.45:
                continue
            vdepth,vseg,_ = render(s,0,cfg)
            bdepth,bseg,_ = render(b,0,cfg)
            if not np.array_equal(vdepth,bdepth) or not np.array_equal(vseg,bseg):
                continue
        belief = CorridorBelief(cfg)
        belief.update(*render(s,0,cfg))
        if group=="D":
            cert = belief.evaluation().cert
            if cert.any() and (feasible_corridors(s,belief.center)&cert).any():
                return scenes
            continue
        if belief.evaluation().cert.any() or not belief.evaluation().amb.any():
            continue
        if unlocking_push(b) is None:
            continue
        bb = CorridorBelief(cfg)
        bb.update(*render(b,0,cfg))
        if bb.evaluation().cert.any():
            continue
        # Each branch starts with the nominal frame. Test one or two side views.
        for sign in (1,-1):
            probe = belief.fork()
            for view in ((5,9) if sign==1 else (6,10)):
                probe.update(*render(s,view,cfg))
                if probe.evaluation().cert.any():
                    from .physics_push_grasp import grasp_result
                    if any(grasp_result(s,probe.pose(i))[0]
                           for i in np.flatnonzero(probe.evaluation().cert)):
                        return scenes
    raise RuntimeError(f"no verified {group} scene for seed {seed}, clutter {count}")
