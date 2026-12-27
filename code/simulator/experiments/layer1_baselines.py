"""CORAL-2.0 Layer 1 online policies. Only observations, measured belief and own actions enter."""
from dataclasses import dataclass, field
from collections import deque

import numpy as np

from coral.config import CELL, GRASPS, HIGH, LOW, OBSTACLE
from coral.corridor_belief import XYZ
from coral.raycast_sensor import rays

ANGLE = np.array([g[0] for g in GRASPS])
METHODS = {
    "A": ("static", "vol", "aff", "collision", "coral", "oracle"),
    "B": ("static", "vol", "aff", "collision", "front", "lateral", "coral", "oracle"),
}
NAMES = {"static": "Static-Grasp", "vol": "Volumetric-IG NBV",
         "aff": "Affordance-NBV", "collision": "CollCheck-Stop",
         "front": "Push-First (Front-Most)", "lateral": "Push-First (Lateral)",
         "coral": "CORAL-Single", "oracle": "Full-Geom Oracle"}


def surface_points(obs):
    pose = obs["camera_pose"]
    depth = obs["depth"].ravel()
    valid = (obs["segmentation"].ravel() == OBSTACLE) & np.isfinite(depth)
    return np.array(pose.origin) + rays(pose)[valid] * depth[valid, None]


def collision_score(obs, belief):
    """Median count of distinct observed obstacle cells along three simple approach strips."""
    if belief.center is None:
        return 0
    pts = surface_points(obs)
    pts = pts[(pts[:, 2] >= .025) & (pts[:, 2] <= .105)]
    if not len(pts):
        return 0
    cells = np.unique(np.floor((pts - LOW) / CELL).astype(int), axis=0)
    xy = LOW[:2] + (cells[:, :2] + .5) * CELL
    delta = xy - belief.center
    counts = []
    for angle in np.deg2rad((-15, 0, 15)):
        c, s = np.cos(angle), np.sin(angle)
        axial = delta @ [c, s]
        lateral = delta @ [-s, c]
        counts.append(np.count_nonzero((axial < -.018) & (abs(lateral) < .046)))
    return sorted(counts)[1]


def observed_clusters(belief):
    # A measured obstacle return already delineates a push candidate at the initial view.
    # Cluster XY footprints, merging neighbouring columns across height.
    hits = belief.scores[OBSTACLE - 1] > 0
    pts = XYZ[hits & (belief.labels != 3)]
    if not len(pts):
        return []
    indices = np.rint((pts[:, :2] - LOW[:2]) / CELL - .5).astype(int)
    columns = {}
    for xy, pt in zip(indices, pts):
        columns.setdefault(tuple(xy), []).append(pt)
    groups = []
    while columns:
        first = next(iter(columns))
        queue = deque([first])
        group = columns.pop(first)
        while queue:
            x, y = queue.popleft()
            for key in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                if key in columns:
                    group.extend(columns.pop(key))
                    queue.append(key)
        groups.append(np.asarray(group))
    return groups


def push_command(belief, lateral=False):
    groups = observed_clusters(belief)
    if not groups:
        return None
    # A low pin applied to the measured footprint reduces tipping torque.
    centers = np.stack([np.median(g[:, :2], axis=0) for g in groups])
    if not lateral:
        j = min(range(len(groups)), key=lambda i: (groups[i][:, 0].min(), centers[i, 0]))
        sign = 1 if centers[j, 1] >= 0 else -1
    else:
        # One-step reduction of possible target support in frontal occlusion shadows.
        # Frontal camera at x=-.28. Use unknown tabletop columns, observed blocker
        # silhouettes and the localized target likelihood, or uniform prior if absent.
        from coral.config import SHAPE
        grid = XYZ.reshape(*SHAPE, 3)[:, :, 0, :2].reshape(-1, 2)
        support = belief.unknown.reshape(SHAPE)[:, :, 2:8].any(axis=2).ravel()
        weights = support.astype(float)
        if belief.center is not None:
            weights *= np.exp(-np.sum((grid-belief.center)**2, axis=1) / (2*.055**2))
        angles = grid[:, 1] / (grid[:, 0] + .28)

        def shadow(g, shift):
            silhouette = (g[:, 1] + shift) / (g[:, 0] + .28)
            return ((grid[:, 0] > g[:, 0].min()) & (angles >= silhouette.min()-.015)
                    & (angles <= silhouette.max()+.015))

        shadows = np.array([shadow(g, 0) for g in groups])
        total = shadows.sum(axis=0)
        candidates = []
        for i, g in enumerate(groups):
            for direction in (-1, 1):
                shift = np.clip(direction*belief.cfg.push_distance,
                                LOW[1]-g[:, 1].min(), HIGH[1]-g[:, 1].max())
                after = total - shadows[i] + shadow(g, shift)
                reduction = weights @ ((total > 0).astype(float) - (after > 0))
                candidates.append((reduction, abs(shift), -centers[i, 0], -i, direction))
        *_, neg_i, sign = max(candidates)
        j = -neg_i
    return {"action":"clear", "position":[*map(float, centers[j]), .025],
            "direction":[0., float(sign)]}


@dataclass
class Policy:
    method: str
    protocol: str
    threshold: float = 0.
    quality: float = .9
    reference_gain: float | None = None
    attempted: set = field(default_factory=set)
    previous: str = ""
    post_clear_looks: int = 0

    def decide(self, obs, belief):
        cfg = belief.cfg
        e = belief.evaluation()
        time_left = float(obs["features"][9]) + 1e-5
        views = int(obs["features"][7])
        available = np.flatnonzero(~obs["visited"])
        can_view = len(available) > 0 and views < cfg.max_views and time_left >= cfg.view_time
        can_clear = (self.protocol == "B" and views < cfg.max_views and
                     time_left >= cfg.clear_time + cfg.view_time + cfg.grasp_time)
        if self.previous == "clear":
            self.attempted.clear()
            self.post_clear_looks = 1
            self.reference_gain = None
            if can_view:
                v = 0 if 0 in available else int(available[np.argmax(obs["view_gains"][available, 1])])
                return {"action":"observe", "view":v}, "verify_after_clear"
            return {"action":"abort"}, "cannot_verify"
        if self.method == "static" and self.previous:
            return {"action":"abort"}, "static_after_attempt"
        valid = e.valid.copy()
        valid[list(self.attempted)] = False
        if self.method == "static":
            eligible = valid & (ANGLE == 0)
        else:
            eligible = valid & e.cert
            if (self.method in ("vol","aff","collision") or
                    (self.method in ("front","lateral") and self.post_clear_looks)) and not eligible.any():
                eligible = valid & ~e.blk & (e.survival >= self.quality)
        if eligible.any() and time_left >= cfg.grasp_time:
            candidates = np.flatnonzero(eligible)
            idx = int(candidates[np.argmax(e.survival[candidates])])
            self.attempted.add(idx)
            return {"action":"grasp","corridor":idx}, "certified" if e.cert[idx] else "quality_or_static"
        if self.method == "static":
            return {"action":"abort"}, "static_no_frontal_grasp"
        if self.method in ("front","lateral"):
            if self.post_clear_looks == 1 and can_view and time_left >= cfg.view_time+cfg.grasp_time:
                self.post_clear_looks += 1
                v = int(available[np.argmax(obs["view_gains"][available,2])])
                return {"action":"observe","view":v}, "post_push_quality_check"
            stop = "push_first"
        elif self.method == "coral" and e.closed:
            stop = "closure"
        else:
            column = {"vol":1,"aff":2,"collision":1,"coral":0}[self.method]
            gains = obs["view_gains"][:, column]
            if self.reference_gain is None:
                self.reference_gain = max(float(gains.max()), 1e-9)
            stop = None
            if self.method in ("vol","aff") and gains.max() <= self.threshold*self.reference_gain:
                stop = "low_gain"
            elif self.method == "collision" and collision_score(obs, belief) >= self.threshold:
                stop = "depth_hits"
            # Reserve a verification frame and action time for the fallback.
            if stop is None:
                reserve = (can_clear and (views+1 >= cfg.max_views or
                           time_left-cfg.view_time < cfg.clear_time+cfg.view_time+cfg.grasp_time))
                if can_view and time_left >= cfg.view_time + cfg.grasp_time and not reserve:
                    top = available[gains[available] == np.max(gains[available])]
                    v = int(top[np.argmax(obs["view_gains"][top, 1])])
                    return {"action":"observe","view":v}, "search"
                stop = "search_budget"
        if can_clear:
            cmd = None
            if self.method == "coral":
                attr = belief.blocker_attribution()
                if attr is not None:
                    cmd = {"action":"clear","position":attr["centroid"].tolist(),
                           "direction":attr["direction"].tolist()}
            if cmd is None:
                cmd = push_command(belief, self.method == "lateral")
            if cmd is not None:
                return cmd, stop
            # No observed contact surface. Another view can reveal one.
            if can_view and time_left >= cfg.view_time+cfg.grasp_time:
                v = int(available[np.argmax(obs["view_gains"][available,1])])
                return {"action":"observe","view":v}, "no_push_surface"
        return {"action":"abort"}, stop

    def act(self, obs, belief):
        action, reason = self.decide(obs, belief)
        self.previous = action["action"]
        return action, reason
