"""Event-driven scheduling over the original continuous multi-bay simulator."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import heapq
import json
import os
from pathlib import Path

import numpy as np

from coral.config import GRASPS, OBSTACLE, TARGET, SimConfig
from coral.corridor_belief import CorridorBelief, XYZ
from coral.multi_bay_env import MultiBayHeteroEnv
from coral.scene_3d import Body, Scene, generate_scene
from coral.single_bay_env import ACTIONS, SingleBayEnv


MIX = {"View-Heavy": (.20, .60, .20), "Balanced": (.25, .35, .40),
       "Block-Heavy": (.15, .25, .60), "Extreme-Block": (.10, .10, .80)}
FULL = "CORAL-MARL"
HET = "HeteroMRTA-RL"
NOREV = "MAPPO-NoRev"
RULE = "Rule-Corridor+Greedy"
NBV = "Decoupled-NBV+Greedy"
OPT = "Optimistic-MRTA+Replan"
CONS = "Conservative-Coalition"
ORACLE = "MIP-Oracle"
ABLATIONS = ("w/o Corridor Decomp", "w/o Closure Cert", "w/o CDG Viewpoint",
             "w/o Blocker Attribution", NOREV, "w/o Intention Sharing")
TRAIN_SEEDS = (101, 202, 303, 404, 505)


@dataclass(frozen=True)
class Variant:
    view_selector: str = "cdg"
    clear_selector: str = "attr"
    use_corridor_features: bool = True
    use_closure_mask: bool = True
    allow_blind_grasp: bool = False
    use_revision: bool = True
    use_intention: bool = True


VARIANTS = {
    FULL: Variant(), RULE: Variant(), NOREV: Variant(use_revision=False),
    HET: Variant("ig", "front", False, False, True),
    NBV: Variant("ig", "front", False, False, True, False),
    OPT: Variant("ig", "front", False, False, True),
    CONS: Variant("ig", "front", False, False, True, False),
    ORACLE: Variant("oracle", "oracle", True, False, True, False),
    ABLATIONS[0]: Variant(use_corridor_features=False),
    ABLATIONS[1]: Variant(use_closure_mask=False, allow_blind_grasp=True),
    ABLATIONS[2]: Variant(view_selector="ig"),
    ABLATIONS[3]: Variant(clear_selector="front"),
    ABLATIONS[5]: Variant(use_intention=False),
}
BAY_DIM, AGENT_DIM = 30, 18
# Approximate full-frame frontal footprint of a nominal cup at the calibrated
# camera distance. Express the raw observable in cup-sized units at the encoder.
RAW_FRAME_FRACTION_SCALE = .04


@lru_cache(maxsize=1536)
def scene_template(regime, seed, clutter, directory):
    """Cache only the immutable output of the original verified generator."""
    if directory is None:
        return generate_scene(regime, seed, clutter)
    path = Path(directory) / f"{seed % 97:02d}" / f"{regime}-{seed}-{clutter}.json"
    if path.exists():
        row = json.loads(path.read_text())
        return Scene(Body(**row["target"]), [Body(**x) for x in row["clutter"]], regime)
    scene = generate_scene(regime, seed, clutter)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(asdict(scene), allow_nan=False))
    os.replace(tmp, path)
    return scene


class Bay(SingleBayEnv):
    def initialize(self, template, sensor_seed):
        self.rng = np.random.default_rng(sensor_seed)
        self._scene = template.copy()
        self.belief = CorridorBelief(self.config)
        self.elapsed = self.disturbance = 0.
        self.views = self.clears = self.grasps = self.wasted_views = 0
        self.status, self.events = "active", []
        self._observe(0)
        self.frontal_fraction = float(np.mean(self.last_frame[1] == TARGET))
        self.blind_failure = self.ever_closed = False
        self.unchanged_grasp_failure = self.last_view_wasted = False
        self.first_clear_views = None

    def _observe(self, view):
        super()._observe(view)
        self._cached_eval = self._cached_gains = None

    def eval_cached(self):
        if self._cached_eval is None:
            self._cached_eval = self.belief.evaluation()
        return self._cached_eval

    def gains_cached(self):
        if self._cached_gains is None:
            self._cached_gains = self.belief.view_gains()
        return self._cached_gains

    def observation(self):
        # The outer scheduler consumes the compact observation once per service.
        return None

    def primitive(self, k, view_selector, clear_selector, raw_grasp=False):
        b = self.belief
        action = {"action": ACTIONS[k]}
        if k == 0:
            gains = self.gains_cached()
            if view_selector == "oracle":
                # Evaluate candidate next camera frames on independent copies.
                from copy import deepcopy
                from coral.raycast_sensor import render
                from coral.physics_push_grasp import feasible_corridors
                def score(v):
                    probe = b.fork()
                    probe.update(*render(self._scene, v, self.config, deepcopy(self.rng)))
                    e = probe.evaluation()
                    hit = (e.cert & feasible_corridors(self._scene, probe.center)).any() if probe.center is not None else False
                    return (hit, e.cert.any(), e.max_survival, gains[v, 0])
                action["view"] = max((v for v in range(13) if v not in b.visited), key=score)
            else:
                action["view"] = int(gains[:, {"cdg": 0, "ig": 1, "aff": 2}[view_selector]].argmax())
        elif k == 1 and clear_selector == "oracle":
            from coral.physics_push_grasp import unlocking_push
            witness = unlocking_push(self._scene)
            if witness:
                action["position"], action["direction"] = witness[0]
        elif k == 1 and clear_selector == "front":
            pts = XYZ[b.labels == OBSTACLE]
            if not len(pts):
                pts = XYZ[b.scores[OBSTACLE-1] > 0]
            if len(pts):
                p = pts[pts[:, 0].argmin()]
                action.update(position=p, direction=(0., 1. if p[1] >= 0 else -1.))
        if k == 1 and self.first_clear_views is None:
            self.first_clear_views = self.views - 1
        was_closed = self.eval_cached().closed
        if k == 2 and raw_grasp and b.center is not None:
            # Approach from the last observed camera direction; no corridor
            # status, survival or collision oracle is consulted by raw baselines.
            origin = self.last_frame[2].origin
            dx, dy = b.center[0]-origin[0], b.center[1]-origin[1]
            angle = np.degrees(np.arctan2(dy, dx))
            action["corridor"] = min(range(len(GRASPS)), key=lambda j:
                                     (abs(GRASPS[j][0]-angle), abs(GRASPS[j][1]), -GRASPS[j][3]))
        if k == 2 and view_selector == "oracle":
            from coral.physics_push_grasp import GraspPose, execute_grasp, feasible_corridors
            feasible = feasible_corridors(self._scene)
            idx = int(feasible.argmax())
            ok, reason, _, energy = execute_grasp(self._scene, GraspPose(*self._scene.target.center, idx), self.config)
            self.grasps += 1
            self.elapsed += self.config.grasp_time
            self.status = "retrieved" if ok else ("budget" if self.elapsed >= self.config.bay_budget else "active")
            info = dict(action="grasp", success=ok, reason=reason, collision_energy=energy)
            reward = 10. * ok - .1 * self.config.grasp_time - (self.status == "budget")
        else:
            _, reward, _, _, info = super().step(action)
        pushed = k == 1 and self._cached_eval is not b._eval
        if pushed:
            # A push invalidates the affected occupancy evidence.
            self._cached_eval = self._cached_gains = None
        if k == 0 and was_closed and not info.get("wasted"):
            from coral.physics_push_grasp import feasible_corridors
            # Evaluator-only union of no measured progress and post-certificate
            # views on a physically blocked scene. No oracle signal in reward.
            info["physically_redundant_view"] = not feasible_corridors(self._scene).any()
            self.wasted_views += int(info["physically_redundant_view"])
        if k == 0:
            self.last_view_wasted = bool(info.get("wasted"))
        if k == 0 or pushed:
            self.unchanged_grasp_failure = False
        if k == 2:
            self.unchanged_grasp_failure = not info.get("success", False)
            self.blind_failure = self.unchanged_grasp_failure
        elif k == 1:
            self.blind_failure = False
        if self.clears == 0:
            self.ever_closed |= self.eval_cached().closed
        return reward, info

    def diagnostics(self):
        return dict(super().diagnostics(), first_clear_views=self.first_clear_views,
                    ever_closed=self.ever_closed)


class EventEnv(MultiBayHeteroEnv):
    def __init__(self, method=FULL, n=9, m=18, *, split="test", horizon=90., length=14.,
                 bay_budget=30., team="SA-Het", mix="Balanced", mode="batch",
                 noise_scale=1., seg_noise=0., clutter=(2, 4),
                 variant=None, cache_dir=None):
        self.method = method
        self.variant = variant or VARIANTS[method]
        self.length, self.split, self.clutter = length, split, clutter
        self.cache_dir = cache_dir
        cfg = SimConfig(bay_budget=bay_budget, noise_scale=noise_scale, seg_noise=seg_noise)
        super().__init__(n, m, cfg, team=team, mode=mode, horizon=horizon, length=length,
                         mix=MIX[mix] if isinstance(mix, str) else mix,
                         revision=self.variant.use_revision)

    def reset(self, *, seed, options=None):
        self.episode_seed = int(seed)
        self.generation = np.zeros(self.m, int)
        self.first_service = np.full(self.m,np.nan)
        self.survival = np.zeros(self.m, dtype=np.float32)
        self.public_outcomes = np.zeros((self.m,2), np.float32)
        self.bay_epoch = 0
        self.last_decision_epoch = np.zeros(self.n, dtype=int)
        self.revision_opportunity = np.zeros(self.n, dtype=bool)
        self.compute_seconds = 0.
        self.decisions = self.dispatched_bits = self.waste_bits = 0
        self.total_return = 0.
        return super().reset(seed=seed, options=options)

    def _activate(self, m):
        gen = int(self.generation[m])
        rng = np.random.default_rng(np.random.SeedSequence([self.episode_seed, m, gen]))
        regime = str(rng.choice(list("DVB"), p=self.mix))
        clutter = int(rng.integers(self.clutter[0], self.clutter[1]+1))
        if "regimes" in self._options:
            regime = self._options["regimes"][m]
        # Separate geometry namespaces. Held-out episodes have disjoint scenes.
        if self.split == "train":
            scene_seed = 3100000 + int(rng.integers(64))
        elif self.split == "dev":
            scene_seed = 4100000 + int(rng.integers(64))
        elif self.split == "dev2":
            if not 460100 <= self.episode_seed < 460116:
                raise ValueError("independent verification uses seeds 460100..460115")
            scene_seed = 4200000 + int(rng.integers(64))
        elif self.split == "test":
            # Cantor pairing gives each (episode, generation, slot) its own
            # nonnegative geometry ID, including for standalone reset(seed=0).
            index = self.episode_seed-8000000
            episode = 2*index if index>=0 else -2*index-1
            pair = (episode+gen)*(episode+gen+1)//2+gen
            scene_seed = 5100000+(pair+m)*(pair+m+1)//2+m
        else:
            raise ValueError(f"unknown split {self.split}")
        sensor_seed = int(rng.integers(2**31))
        self.generation[m] += 1
        bay = Bay(self.cfg)
        template = scene_template(regime, scene_seed, clutter, self.cache_dir)
        bay.initialize(template, sensor_seed)
        self.bays[m], self.birth[m] = bay, self.time
        self.first_service[m] = np.nan
        self._refresh(m)
        self.counts["arrived"] += 1
        self.events.append((self.time, "arrival", m))

    def _refresh(self, m):
        b = self.bays[m]
        var = self.variant
        e = b.eval_cached()
        self.survival[m] = e.max_survival if var.use_corridor_features else 0.
        self.public_outcomes[m] = b.unchanged_grasp_failure, b.last_view_wasted
        if b.clears == 0:
            b.ever_closed |= e.closed
        if var.use_corridor_features:
            self.features[m] = b.features()
            self.demand[m] = ((0, 0, 1) if e.cert.any() else (0, 1, 1) if e.closed else (1, 0, 0))
        else:
            self.features[m] = 0.
            self.features[m, [0, 7, 8, 9, 10]] = (b.frontal_fraction, b.views, b.clears,
                                                   self.cfg.bay_budget-b.elapsed, b.status == "active")
            self.demand[m] = False
        mask = b.action_mask(safe=False)[:3]
        if var.use_closure_mask:
            if e.cert.any():
                mask[:2] = False
            elif e.closed:
                mask[[0, 2]] = False
            else:
                mask[1] &= not mask[0] or (b.views >= 3 and e.max_survival < .25)
                mask[2] = False
        elif not var.allow_blind_grasp:
            mask[2] &= e.cert.any()
        if self.method == ORACLE:
            mask[2] = b.status == "active" and self.cfg.bay_budget-b.elapsed >= self.cfg.grasp_time
        self.actions_available[m] = mask
        if b.status != "active":
            self.demand[m] = False

    def action_mask(self, i):
        mask = super().action_mask(i)
        if self.state[i] == 1:
            if self.last_decision_epoch[i] >= self.bay_epoch or not self.revision_opportunity[i]:
                mask[:] = False
            mask[self.target[i], self.skill[i]] = False
        return mask

    def _dispatch(self, commands):
        first = len(self.events)
        # The simulator also accepts explicit cancellation outside the actor's
        # discrete action set. Apply the same event eligibility to that API.
        commands = {i:cmd for i,cmd in commands.items()
                    if not (cmd is None and 0 <= i < self.n and self.state[i] == 1
                            and (self.last_decision_epoch[i] >= self.bay_epoch or not self.revision_opportunity[i]))}
        super()._dispatch(commands)
        for ev in self.events[first:]:
            if ev[1] == "cancel":
                self.counts["revisions"] += 1
            if ev[1] == "dispatch":
                i = ev[2]
                bits = int(self.capabilities[i].sum())
                self.dispatched_bits += bits
                self.waste_bits += bits - 1

    def _arrive(self, i):
        m = self.target[i]
        super()._arrive(i)
        if self.state[i] == 2 and np.isnan(self.first_service[m]):
            self.first_service[m] = self.time

    def _finish_service(self, i):
        m, k = int(self.target[i]), int(self.skill[i])
        bay = self.bays[m]
        before = bay.disturbance
        old = bay.eval_cached()
        _, info = bay.primitive(k, self.variant.view_selector, self.variant.clear_selector,
                                     raw_grasp=self.method in (HET, NBV, OPT, CONS))
        redundant = (info.get("wasted", False) or info.get("physically_redundant_view", False)
                     or (k == 1 and bay._scene.regime in "DV")
                     or (k == 2 and not info.get("success", False)))
        self.waste_bits += int(redundant)
        self._release(i)
        self._refresh(m)
        self.events.append((self.time, "service_end", int(i), m, info))
        if bay.status != "active" or not self.actions_available[m].any():
            if bay.status == "active":
                bay.status = "budget"
            self._archive(m)
        new = bay.eval_cached()
        reward = 10. * bool(info.get("success")) if k == 2 else 0.
        if k != 2 and bay.status == "active":
            reward += 1.2 * (not old.cert.any() and new.cert.any())
            reward += .8 * (not old.closed and new.closed)
        if k == 1:
            progressed = not new.closed or new.blk.sum() < old.blk.sum()
            reward += .6 * (old.closed and progressed and bay.status == "active" and bool(info.get("contact")))
            reward -= .5 + .15 * (bay.disturbance-before)
        reward -= .30 * bool(info.get("wasted"))
        self.agent_credit[i] += reward
        return reward

    def _archive(self, m):
        super()._archive(m)
        self.survival[m] = 0.
        self.public_outcomes[m] = 0.
        self.records[-1]["first_service"] = self.first_service[m]
        if self.mode == "dynamic":
            # Exogenous respawn lag is indexed by physical slot and generation.
            # The common initial arrival schedule is independent of action order.
            self.arrivals = [(t, j) for t, j in self.arrivals if j != m]
            rng = np.random.default_rng([self.episode_seed, m, int(self.generation[m]), 8123])
            self.arrivals.append((self.time + rng.uniform(1., 6.), m))
            heapq.heapify(self.arrivals)

    def step(self, commands=None):
        if self.time >= self.horizon or (self.mode == "batch" and len(self.records) == self.m):
            raise RuntimeError("episode has ended")
        self.agent_credit = np.zeros(self.n, np.float32)
        moving = self.state == 1
        start = self.time
        event_start = len(self.events)
        if commands:
            self._dispatch(commands)
            self.next_event = self._next_event()
        revisions = [e[2] for e in self.events[event_start:] if e[1] in ("dispatch", "cancel") and moving[e[2]]]
        self.last_decision_epoch[self.state == 1] = self.bay_epoch
        # The base integrator consumes aisle turns before the next service or arrival.
        # A zero-distance dispatch must complete at exactly the current timestamp.
        reward = 0.
        while True:
            end = min(self.eta.min(), self.arrivals[0][0] if self.arrivals else np.inf, self.horizon)
            self.dt = max(float(end - self.time), np.spacing(max(self.time, 1.)))
            self._snapshot = None
            index = len(self.events)
            obs, increment, done, trunc, info = super().step()
            reward += increment
            events = self.events[index:]
            changed_bays = {e[2] if e[1] == "arrival" else e[3] for e in events
                            if e[1] in ("arrival", "service_end")}
            if changed_bays:
                self.bay_epoch += 1
                ids = sorted(changed_bays)
                offered = (self.actions_available[ids] & (self.intentions[ids] == 0)
                           & (self.lock[ids, None] < 0)).any(axis=0)
                self.revision_opportunity = (self.capabilities & offered).any(axis=1)
                moving = np.flatnonzero(self.state == 1)
                self.revision_opportunity[moving] |= ~self.actions_available[self.target[moving], self.skill[moving]]
                break
            if done or trunc or any(e[1] == "stale_arrival" for e in events):
                break
            # An on-time robot arrival only locks its existing reservation. No
            # new task or idle robot becomes available until the next event.
        # The base integrator already charges 0.01 per elapsed second.
        reward -= .005 * (self.time-start) + .20 * len(revisions)
        if done or trunc:
            retrieved = sum(r["status"] == "retrieved" for r in self.records)
            reward -= self.counts["arrived"] - retrieved
        self.decisions += 1
        self.total_return += reward
        info["agent_credit"] = self.agent_credit
        return obs, reward, done, trunc, info

    def actor_state(self):
        xy = self.positions()
        eta = np.where(np.isfinite(self.eta), np.maximum(0., self.eta-self.time), 0.)
        agents = np.zeros((self.n, AGENT_DIM), np.float32)
        agents[:, :3] = self.capabilities
        agents[:, 3] = self.speeds
        agents[np.arange(self.n), 4+self.state] = 1.
        agents[:, 7:9] = xy / self.length
        agents[:, 9] = eta / self.horizon
        busy = self.target >= 0
        agents[np.where(busy)[0], 10+self.skill[busy]] = 1.
        agents[busy, 13:15] = self.bay_xy[self.target[busy]] / self.length
        agents[:, 15] = (self.horizon-self.time) / self.horizon
        agents[:, 16:18] = self.length / self.horizon, 1. / self.horizon
        bays = np.zeros((self.m, BAY_DIM), np.float32)
        bays[:, :12] = self.features
        if not self.variant.use_corridor_features:
            bays[:, 0] /= RAW_FRAME_FRACTION_SCALE
        bays[:, 4] /= 100.
        bays[:, 7:10] /= [13., 8., self.cfg.bay_budget]
        bays[:, 12:15] = self.demand
        bays[:, 15:17] = self.bay_xy / self.length
        bays[:, 18] = self.lock >= 0
        bays[:, 19:22] = self.intentions
        bays[:, 22:25] = 1.
        for i in np.flatnonzero(busy):
            m, k = self.target[i], self.skill[i]
            bays[m, 22+k] = min(bays[m, 22+k], eta[i]/self.horizon)
        bays[:, 25] = (self.horizon-self.time) / self.horizon
        bays[:, 26] = (self.time-self.birth)/self.horizon
        bays[:, 27] = self.survival
        bays[:, 28:30] = self.public_outcomes
        # These are common CTDE tokens. The actor removes its own reservation
        # and constructs the ego-specific privacy mask before embedding them.
        eligibility = (self.state == 0) | ((self.state == 1) & self.revision & self.revision_opportunity & (self.last_decision_epoch < self.bay_epoch))
        masks = np.zeros((self.n, 1+3*self.m), bool)
        masks[:, 0] = True  # stay preserves an outstanding command
        for i in np.flatnonzero(eligibility):
            masks[i, 1:] = self.action_mask(i).ravel()
        return agents, bays, masks

    def critic_privilege(self):
        return np.array([sum(b is not None and b._scene.regime == regime for b in self.bays)/self.m
                         for regime in "DVB"], np.float32)

    def metrics(self):
        rows = self.records + [dict(b.diagnostics(), arrival=self.birth[m], end=self.time,
                                    first_service=self.first_service[m])
                               for m, b in enumerate(self.bays) if b is not None]
        total = len(rows)
        hits = [r for r in rows if r["status"] == "retrieved"]
        def sub(regime, f):
            vals = [f(r) for r in rows if r["regime"] == regime]
            return float(np.mean(vals)) if vals else None
        waste = self.waste_bits + self.counts["wasted_assignments"]
        cycles = [r["end"]-r["arrival"] for r in hits]
        waits = [r["first_service"]-r["arrival"] for r in rows if np.isfinite(r["first_service"])]
        span = max(r["end"] for r in hits) if len(hits)==total and self.mode=="batch" else self.horizon
        return dict(retrieval_rate=len(hits)/total, retrieved=len(hits), arrived=total,
                    makespan=span, throughput=60*len(hits)/max(span, 1e-9),
                    mean_cycle_time=float(np.mean(cycles)) if cycles else None,
                    mean_wait_time=float(np.mean(waits)) if waits else None,
                    wasted_views_per_bay=sum(r["wasted_views"] for r in rows)/total,
                    awar=waste/max(1, self.dispatched_bits), wasted_bits=waste,
                    dispatched_bits=self.dispatched_bits, clearings_per_bay=sum(r["clears"] for r in rows)/total,
                    unnecessary_clearings_on_DV=sum(r["clears"] for r in rows if r["regime"] in "DV"),
                    disturbance=sum(r["disturbance"] for r in rows), revisions_per_episode=self.counts["revisions"],
                    views_regime_V=sub("V", lambda r:r["views"]-1), views_regime_B=sub("B",lambda r:r["views"]-1),
                    early_escalation_rate_B=sub("B",lambda r:r["first_clear_views"] in (0,1,2)),
                    false_escalation_rate_V=sub("V",lambda r:r["first_clear_views"] is not None),
                    false_closure_rate_V=sub("V",lambda r:r["ever_closed"]),
                    closure_rate_B=sub("B",lambda r:r["ever_closed"]), reward=self.total_return,
                    decisions=self.decisions, compute_ms_per_decision=1000*self.compute_seconds/max(1,self.decisions))

