"""Dispatchers consume sensed state, public service outcomes, and travel times."""
import numpy as np

from .env_wrapper import CONS, NBV, OPT, RULE


def greedy(env):
    pos = env.positions()
    wanted = np.zeros_like(env.actions_available)
    priorities = np.zeros_like(wanted, dtype=float)
    for m, bay in enumerate(env.bays):
        if bay is None:
            continue
        available = env.actions_available[m]
        if env.method == RULE:
            e = bay.eval_cached()
            k = 2 if e.cert.any() else 1 if e.closed or not available[0] else 0
        else:
            # Fixed on development observations: direct cups filled 3.35–4.10%
            # of the frame on dev seed 450001, occluded cups 0.36–1.37%.
            direct = bay.frontal_fraction >= .022
            if env.method == OPT:
                k = 1 if bay.blind_failure else 2
            elif env.method == CONS:
                k = 2 if (direct or bay.clears) and not bay.blind_failure else 1
            elif env.method == NBV:
                gain = bay.gains_cached()[:, 1].max()
                observe = not direct and not bay.clears and bay.views < 5 and gain > 1.
                k = 0 if observe else 1 if bay.blind_failure else 2
            else:
                raise ValueError(env.method)
            if k == 2 and not available[2] and available[0]:
                k = 0
        if available[k]:
            wanted[m, k] = True
            priorities[m, k] = (2., 3., 5.)[k] + .5*(env.time-env.birth[m])/env.horizon
    distances = abs(pos[:, None]-env.bay_xy[None]).sum(-1)
    options = []
    for i in range(env.n):
        if env.state[i] == 2 or (env.state[i] == 1 and not env.revision):
            continue
        mask = env.action_mask(i) & wanted
        for m, k in zip(*np.where(mask)):
            if env.state[i] == 1 and (m, k) == (env.target[i], env.skill[i]):
                continue
            utility = priorities[m, k] / (1. + distances[i, m]/env.speeds[i])
            if env.state[i] == 1:
                old_m, old_k = env.target[i], env.skill[i]
                old = priorities[old_m, old_k]/(1.+max(0., env.eta[i]-env.time))
                if utility < 1.5*old + .1:
                    continue
            options.append((-utility, i, m, k))
    commands, used = {}, set()
    for _, i, m, k in sorted(options):
        if i not in commands and m not in used:
            commands[i] = (m, k)
            used.add(m)
    return commands

