"""Synchronous multi-environment MAPPO with a shared actor and event-level GAE."""
from collections import defaultdict
from dataclasses import dataclass
import io
import multiprocessing as mp
import time
import traceback

import numpy as np
import torch
from torch.distributions import Categorical

from .env_wrapper import EventEnv
from .networks import Model


ROLLOUT_TEMPERATURE = .60


def tensor(x, device):
    return torch.as_tensor(x, device=device)


def setup_compute(device, trainer=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if device.startswith("cuda"):
        # The allocator budget leaves room for CUDA context and cuBLAS workspaces.
        torch.cuda.set_per_process_memory_fraction(min(1., 1.35*1024**3/torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32 = True


def snapshot(env, privileged=True):
    a, b, masks = env.actor_state()
    return (a, b, masks, env.critic_privilege() if privileged else None)


@torch.inference_mode()
def decide(model, states, device, rng=None, training=False):
    """Batched inference, with sequential same-skill reservations at a shared epoch."""
    a = tensor(np.stack([x[0] for x in states]), device)
    b = tensor(np.stack([x[1] for x in states]), device)
    masks = np.stack([s[2] for s in states])
    owners, egos = np.where(masks[:, :, 1:].any(-1))
    if len(egos):
        # Resolve simultaneous reservations using public travel geometry. Give
        # an idle specialist with few nearby alternatives its first choice.
        robots = np.stack([x[0] for x in states])[owners, egos]
        sites = np.stack([x[1] for x in states])[owners, :, 15:17]
        eta = np.abs(robots[:, None, 7:9]-sites).sum(-1) / robots[:, 3:4]
        legal = masks[owners, egos, 1:].reshape(len(egos), sites.shape[1], 3).any(-1)
        ordered = np.sort(np.where(legal, eta, np.inf), axis=1)
        first = ordered[:, 0]
        second = ordered[:, 1] if ordered.shape[1]>1 else np.full_like(first,np.inf)
        gap = np.where(np.isfinite(second), second-first, np.inf)
        order = np.lexsort((egos, first, -gap, robots[:, :3].sum(-1), robots[:, 5], owners))
        owners, egos = owners[order], egos[order]
    logits = []
    # Bound activations for 96 bays independently of the number of active agents.
    for start in range(0, len(egos), 24):
        stop = start+24
        ids = tensor(owners[start:stop], device)
        robots = tensor(egos[start:stop], device)
        allowed = tensor(masks[owners[start:stop], egos[start:stop]], device)
        logits.append(model.actor(a[ids], b[ids], robots, allowed).cpu().numpy())
    values = [None]*len(states)
    if training:
        p = tensor(np.stack([s[3] for s in states]), device)
        values = model.critic(a, b, p).cpu().tolist()
    commands = [{} for _ in states]
    samples = [[] for _ in states]
    reserved = [set() for _ in states]
    for owner, ego, row in zip(owners, egos, np.concatenate(logits) if logits else ()):
        mask = masks[owner, ego].copy()
        if reserved[owner]:
            mask[list(reserved[owner])] = False
        if not mask[1:].any():
            # Stay is certain after the earlier reservations. This robot
            # supplies neither a policy gradient nor an entropy observation.
            continue
        row = np.where(mask, row, -1e9)
        if rng is None:
            action = int(row.argmax())
        else:
            p = np.exp((row-row.max()).astype(np.float64)/ROLLOUT_TEMPERATURE)
            p /= p.sum()
            sampler = rng[owner] if isinstance(rng, list) else rng
            action = int(sampler.choice(len(p), p=p))
            samples[owner].append((int(ego), mask, action, float(np.log(p[action]))))
        if action:
            commands[owner][int(ego)] = divmod(action-1, 3)
            reserved[owner].add(action)
    return commands, values, samples


def individual_dispatch_cost(env, i):
    """Training-only action cost in advantage units, measured before dispatch."""
    moving = env.state[i] == 1
    retained_leg_legal = moving and env.actions_available[env.target[i], env.skill[i]] and env.lock[env.target[i]] < 0
    return .25 * retained_leg_legal + .08 * (int(env.capabilities[i].sum()) - 1)


def _collect(configs, model):
    envs, states, trajectories, results, streams = [], {}, [], [], []
    outstanding = [{} for _ in configs]
    contributors = [{} for _ in configs]
    for i, (cfg, seed, policy_seed) in enumerate(configs):
        env = EventEnv(**cfg)
        env.reset(seed=seed)
        envs.append(env)
        states[i] = snapshot(env, privileged=policy_seed is not None)
        trajectories.append([])
        results.append(None)
        streams.append(None if policy_seed is None else np.random.default_rng(policy_seed))
    train = streams[0] is not None
    while states:
        ids = list(states)
        tic = time.perf_counter()
        rng = [streams[i] for i in ids] if train else None
        commands, values, samples = decide(model, list(states.values()), "cpu", rng, train)
        latency = (time.perf_counter()-tic)/len(ids)
        for i, cmd, value, sample in zip(ids, commands, values, samples):
            env = envs[i]
            env.compute_seconds += latency
            start, first = env.time, len(env.events)
            costs = {i: individual_dispatch_cost(env, i) for i in cmd} if train else {}
            _, reward, done, trunc, info = env.step(cmd)
            if train:
                path = trajectories[i]
                current = len(path)
                local_cost = np.zeros(env.n, np.float32)
                path.append((states[i], value, sample, reward, np.zeros(env.n,np.float32), env.time-start, local_cost))
                pending = outstanding[i]
                for event in env.events[first:]:
                    t, kind, robot = event[:3]
                    if kind == "dispatch":
                        local_cost[robot] = costs[robot]
                        if robot in pending:
                            origin, depart, _, _ = pending.pop(robot)
                            path[origin][4][robot] -= (.20 + .015*(t-depart))/10.
                        pending[robot] = (current, t, event[3], event[4])
                    elif kind == "arrival":
                        contributors[i].pop(event[2], None)
                    elif kind == "service_end" and robot in pending:
                        origin, depart, bay, skill = pending.pop(robot)
                        path[origin][4][robot] += (info["agent_credit"][robot]-.015*(t-depart))/10.
                        outcome = event[4]
                        chain = contributors[i].setdefault(bay, [])
                        if (skill == 0 and not outcome.get("wasted")) or (skill == 1 and outcome.get("contact")):
                            chain.append((origin, robot, t))
                        if skill == 2 and outcome.get("success") and chain:
                            # Share realized retrieval credit with the observed
                            # views and contacts that preceded it in this bay.
                            weights = np.exp([(finish-t)/30. for _,_,finish in chain])
                            for (originating, helper, _), weight in zip(chain, weights/weights.sum()):
                                path[originating][4][helper] += weight
                            contributors[i].pop(bay)
                for robot in list(pending):
                    if done or trunc or env.state[robot] == 0:
                        origin, depart, _, _ = pending.pop(robot)
                        path[origin][4][robot] -= .015*(env.time-depart)/10.
            if done or trunc:
                results[i] = env.metrics()
                del states[i]
            else:
                states[i] = snapshot(env, privileged=train)
    return trajectories, results


def _worker(pipe):
    setup_compute("cpu")
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass
    try:
        model = Model().eval()
        while True:
            task = pipe.recv()
            if task is None:
                break
            configs, weights, share_intention = task
            model.actor.share_intention = share_intention
            model.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
            pipe.send(("result", _collect(configs, model)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


class Pool:
    def __init__(self, workers=3):
        if not 1 <= workers <= 3:
            raise ValueError("at most three rollout workers plus one trainer")
        self.pipes, self.processes = [], []
        ctx = mp.get_context("spawn")
        for _ in range(workers):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(child,), daemon=True)
            process.start()
            child.close()
            self.pipes.append(parent)
            self.processes.append(process)

    def rollouts(self, configs, model, device, rng=None):
        # Send one frozen policy per update. Workers execute complete episodes
        # locally, avoiding a device synchronization and a pipe round trip per event.
        weights = io.BytesIO()
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, weights)
        weights = weights.getvalue()
        jobs = [(cfg, seed, int(rng.integers(2**63-1)) if rng is not None else None)
                for cfg,seed in configs]
        paths, metrics = [None]*len(jobs), [None]*len(jobs)
        count = min(len(jobs),len(self.pipes))
        for i in range(count):
            self.pipes[i].send((jobs[i::count], weights, model.actor.share_intention))
        for i in range(count):
            kind, payload = self.pipes[i].recv()
            if kind=="error":
                raise RuntimeError(payload)
            paths[i::count], metrics[i::count] = payload
        return paths, metrics

    def close(self):
        for pipe in self.pipes:
            if not pipe.closed:
                try:
                    pipe.send(None)
                except (BrokenPipeError, OSError):
                    pass
                pipe.close()
        for child in self.processes:
            child.join()


@dataclass
class PPOConfig:
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    value_clip: float = .2
    grad_clip: float = .5
    epochs: int = 4
    batch: int = 128
    credit_coef: float = .30
    discount_time_seconds: float = 2.
    value_coef: float = .5
    learning_rate: float = 3e-4


def update(model, optimizer, paths, device, rng, cfg, entropy_coef, scaler=None, train_networks=None):
    actor, critic = train_networks or (model.actor, model.critic)
    states, old_values, returns, advantages, actors = [], [], [], [], []
    for path in paths:
        next_v = gae = 0.
        for state, value, sample, reward, credit, dt, cost in reversed(path):
            # Equivalent physical delays receive equal discounts across team sizes.
            steps = dt / cfg.discount_time_seconds
            discount, trace = cfg.gamma**steps, cfg.gae_lambda**steps
            # Fixed reward scale for the critic; unscaled environment returns are logged.
            delta = reward/10. + discount*next_v - value
            gae = delta + discount*trace*gae
            idx = len(states)
            states.append(state)
            old_values.append(value)
            returns.append(value+gae)
            advantages.append(gae)
            actors.extend((idx, *x, cfg.credit_coef*credit[x[0]] - cost[x[0]]) for x in sample)
            next_v = value
    adv = np.array(advantages, np.float32)
    def arr(x):
        return tensor(np.asarray(x), device)
    agents, bays = (arr(np.stack([s[j] for s in states])) for j in (0,1))
    privileged = arr(np.stack([s[3] for s in states]))
    old_v, ret = arr(np.float32(old_values)), arr(np.float32(returns))
    index, ego, masks, act, old_log, credit_bonus = zip(*actors)
    base_masks = arr(np.stack([states[i][2][robot] for i,robot in zip(index,ego)]))
    sample_adv = adv[list(index)] + np.asarray(credit_bonus, np.float32)
    sample_adv = (sample_adv - sample_adv.mean()) / (sample_adv.std() + 1e-6)
    index, ego, masks, act, old_log, sample_adv = (arr(x) for x in
        (index, ego, np.stack(masks), act, np.float32(old_log), sample_adv))
    logs = defaultdict(list)
    use_cuda = torch.device(device).type == "cuda"
    dtype = torch.bfloat16 if use_cuda and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    for _ in range(cfg.epochs):
        values = rng.permutation(len(states))
        choices = rng.permutation(len(actors))
        for off in range(0, len(choices), cfg.batch):
            batch = choices[off:off+cfg.batch]
            ix = index[batch]
            with torch.autocast(device_type=torch.device(device).type, dtype=dtype, enabled=use_cuda):
                logits = actor(agents[ix], bays[ix], ego[batch], base_masks[batch])
            policy = Categorical(logits=logits.masked_fill(~masks[batch],-1e9)/ROLLOUT_TEMPERATURE, validate_args=False)
            ratio = (policy.log_prob(act[batch])-old_log[batch]).exp()
            obj = ratio*sample_adv[batch]
            clipped = ratio.clamp(1-cfg.clip, 1+cfg.clip)*sample_adv[batch]
            entropy = policy.entropy().mean()
            aloss = -torch.minimum(obj, clipped).mean()-entropy_coef*entropy
            # Traverse every value target once per epoch.
            lo = off*len(values)//len(choices)
            hi = min((off+len(batch))*len(values)//len(choices), len(values))
            vi = values[lo:hi]
            vloss = torch.zeros((), device=device)
            if len(vi):
                with torch.autocast(device_type=torch.device(device).type, dtype=dtype, enabled=use_cuda):
                    v = critic(agents[vi], bays[vi], privileged[vi]).float()
                vclip = old_v[vi]+(v-old_v[vi]).clamp(-cfg.value_clip, cfg.value_clip)
                vloss = .5*torch.maximum((v-ret[vi]).square(), (vclip-ret[vi]).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss = aloss + cfg.value_coef*vloss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            if scaler is None:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            for k, v in (("actor_loss",aloss),("critic_loss",vloss),("entropy",entropy),("gradient_norm",norm)):
                logs[k].append(v.detach())
    return {k:float(torch.stack(v).mean().cpu()) for k,v in logs.items()}

