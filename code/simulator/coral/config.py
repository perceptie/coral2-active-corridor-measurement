"""All lengths in metres, angles in degrees and action times in seconds."""
from dataclasses import dataclass

import numpy as np

LOW = np.array([0., -.18, 0.])
HIGH = np.array([.36, .18, .27])
CELL = .015
SHAPE = (24, 24, 18)
MISS, WALL, OBSTACLE, TARGET = range(4)
WALL_THICKNESS = .012
FRONT_ANGLES = (-55, -27, -21, -15, -9, -4, 0, 4, 9, 15, 21, 27, 55)
# Palm and fingers stay level. Pitch is the slope of the insertion trajectory.
# Each tuple is (pitch, contact height, jaw opening).
GRASPS = tuple((a, p, h, w) for a in FRONT_ANGLES
               for p, h, w in ((0, .044, .085), (0, .071, .082),
                                (12, .057, .085), (25, .068, .082))
               if abs(a) < 55 or p in (0,) )
LIFT = .012
FINGER_LENGTH = .07
FINGER_THICK = .015
PALM_DEPTH = .05

@dataclass(frozen=True)
class SimConfig:
    height: int = 48
    width: int = 64
    hfov: float = 57.
    noise_scale: float = 1.
    seg_noise: float = 0.
    free_threshold: float = -.65
    block_threshold: float = 1.6
    collision_risk_limit: float = .10
    free_log_likelihood_ratio: float = -3.
    hit_log_likelihood_ratio: float = 1.1
    view_time: float = 1.6
    clear_time: float = 4.
    grasp_time: float = 3.
    bay_budget: float = 30.
    max_views: int = 13
    push_distance: float = .086

    def __post_init__(self):
        if min(self.width, self.height) < 2 or not 0 < self.hfov < 170:
            raise ValueError("invalid pinhole intrinsics")
        if self.noise_scale < 0 or not 0 <= self.seg_noise <= 1:
            raise ValueError("invalid sensor noise")
        if not self.free_threshold < 0 < self.block_threshold:
            raise ValueError("invalid log-odds thresholds")
        if not (0 < self.collision_risk_limit < 1 and self.free_log_likelihood_ratio < 0
                and self.hit_log_likelihood_ratio > 0):
            raise ValueError("invalid Bayesian sensor parameters")
        if min(self.view_time, self.clear_time, self.grasp_time, self.bay_budget,
               self.push_distance) <= 0 or not 1 <= self.max_views <= 13:
            raise ValueError("invalid action cost, budget or view limit")
