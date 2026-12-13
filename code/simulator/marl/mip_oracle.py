"""Privileged scheduling MILP, with verified route incumbents and physical execution."""
from collections import deque
import time

import numpy as np
import pulp

def warm_route(env, chains):
    """Construct a feasible schedule for the ideal service-chain routing problem."""
    free = np.full(env.n, env.time)
    pos = env.positions().copy()
    unplanned = set(chains)
    assigned = {}
    durations = (env.cfg.view_time, env.cfg.clear_time, env.cfg.grasp_time)
    while unplanned:
        best = None
        for m in sorted(unplanned):
            loc = pos.copy()
            ready = free.copy()
            since = env.time
            route = []
            for j, k in enumerate(chains[m]):
                reach = ready+abs(loc-env.bay_xy[m]).sum(1)/env.speeds
                reach[env.capabilities[:, k]==0] = np.inf
                i = int(reach.argmin())
                start = max(since, reach[i])
                since = start + durations[k]
                route.append(((m, j), (i, float(start))))
                loc[i], ready[i] = env.bay_xy[m], since
            score = (since, m)
            if best is None or score < best[0]:
                best = (score, loc, ready, route)
        (end, m), pos, free, route = best
        if end > env.horizon:
            break
        unplanned.remove(m)
        assigned.update(route)
    return assigned


def solve(env, chains, seconds=15., scratch=None):
    """Add violated robot travel disjunctions to a relaxation until feasible or timed out.

    The relaxation admits every globally feasible route. A feasible optimum of
    a solved relaxation is globally optimal for these ideal service chains.
    """
    begin = time.monotonic()
    deadline = begin + max(0., seconds)
    durations = (env.cfg.view_time, env.cfg.clear_time, env.cfg.grasp_time)
    jobs = [(m,j) for m,chain in chains.items() for j in range(len(chain))]
    kind = {job:chains[job[0]][job[1]] for job in jobs}
    dur = {job:durations[kind[job]] for job in jobs}
    robots = {j:np.flatnonzero(env.capabilities[:,kind[j]]).tolist() for j in jobs}
    warm = warm_route(env, chains)
    def quality(route):
        count = sum((m,len(chain)-1) in route for m,chain in chains.items())
        end = max((s+dur[j] for j,(_,s) in route.items()),default=env.time)
        return count, -end
    best = warm
    upper_bound = len(chains)*(env.horizon+1)-env.time
    status, relax_status = "feasible_heuristic_incumbent", "not_solved"
    solved = cuts = 0
    if seconds > 0 and jobs:
        prob = pulp.LpProblem("ideal_regime_chain_routing", pulp.LpMaximize)
        keep = {m:pulp.LpVariable(f"retrieve_{m}",cat="Binary") for m in chains}
        start = {j:pulp.LpVariable(f"t_{j[0]}_{j[1]}",env.time,env.horizon) for j in jobs}
        x = {(i,j):pulp.LpVariable(f"x_{i}_{j[0]}_{j[1]}",cat="Binary") for j in jobs for i in robots[j]}
        end = pulp.LpVariable("makespan",env.time,env.horizon)
        big = env.horizon+2*env.length/env.speeds.min()+max(durations)
        prob += (env.horizon+1)*pulp.lpSum(keep.values())-end
        position = env.positions()
        for j in jobs:
            m, stage = j
            prob += pulp.lpSum(x[i,j] for i in robots[j])==keep[m]
            prob += end >= start[j]+dur[j]-big*(1-keep[m])
            if stage:
                prev = (m,stage-1)
                prob += start[j] >= start[prev]+dur[prev]-big*(1-keep[m])
            for i in robots[j]:
                travel = abs(position[i]-env.bay_xy[m]).sum()/env.speeds[i]
                prob += start[j] >= env.time+travel-big*(1-x[i,j])
        installed = set()
        order = {}
        while time.monotonic()+.15 < deadline:
            # All CBC starts satisfy the complete (unrelaxed) problem.
            for m in keep:
                keep[m].setInitialValue(int((m,0) in best))
            for j in jobs:
                i, s = best.get(j, (-1,env.time))
                start[j].setInitialValue(float(np.clip(s,env.time,env.horizon)))
                for r in robots[j]:
                    x[r,j].setInitialValue(int(r==i))
            end.setInitialValue(min(env.horizon,-quality(best)[1]))
            for (i,a,b), var in order.items():
                var.setInitialValue(int(a in best and b in best and best[a][1]<=best[b][1]))
            solver = pulp.PULP_CBC_CMD(msg=False, threads=1, timeLimit=max(.05,deadline-time.monotonic()-.1),warmStart=True)
            if scratch:
                solver.tmpDir = str(scratch)
            prob.solve(solver)
            solved += 1
            relax_status = pulp.LpStatus[prob.status]
            if prob.sol_status not in (pulp.LpSolutionOptimal,pulp.LpSolutionIntegerFeasible):
                break
            if prob.sol_status==pulp.LpSolutionOptimal:
                upper_bound=min(upper_bound,float(pulp.value(prob.objective)))
            candidate = {}
            for j in jobs:
                selected = [i for i in robots[j] if (x[i,j].value() or 0.)>.5]
                if selected:
                    candidate[j]=(selected[0], float(start[j].value()))
            conflicts = set()
            for i in range(env.n):
                route = sorted((s,j) for j,(r,s) in candidate.items() if r==i)
                for (s,a),(t,b) in zip(route,route[1:]):
                    travel = abs(env.bay_xy[a[0]]-env.bay_xy[b[0]]).sum()/env.speeds[i]
                    if t+1e-4 < s+dur[a]+travel:
                        a,b=sorted((a,b))
                        conflicts.add((i,a,b))
            if not conflicts:
                if quality(candidate)>=quality(best):
                    best = candidate
                status = "optimal" if prob.sol_status==pulp.LpSolutionOptimal else "feasible_cbc_incumbent"
                break
            new = conflicts-installed
            if not new:
                break
            for i,a,b in sorted(new):
                z = pulp.LpVariable(f"ord_{i}_{a[0]}_{a[1]}_{b[0]}_{b[1]}",cat="Binary")
                order[i,a,b] = z
                travel = abs(env.bay_xy[a[0]]-env.bay_xy[b[0]]).sum()/env.speeds[i]
                off = 2-x[i,a]-x[i,b]
                prob += start[b] >= start[a]+dur[a]+travel-big*(1-z+off)
                prob += start[a] >= start[b]+dur[b]+travel-big*(z+off)
            installed.update(new)
            cuts += len(new)
    incumbent=(env.horizon+1)*quality(best)[0]+quality(best)[1]
    report = dict(status=status, last_relaxation=relax_status, cbc_solves=solved, disjunctions_added=cuts,
                  ideal_objective_incumbent=incumbent,ideal_objective_upper_bound=max(incumbent,upper_bound),
                  wall_seconds=time.monotonic()-begin,ideal_planned_retrievals=quality(best)[0],
                  ideal_planned_makespan=-quality(best)[1], budget_seconds=seconds)
    return best, report


class Oracle:
    def __init__(self, timeout=15., scratch=None):
        self.timeout, self.scratch = timeout, scratch
        self.reports = []
        self.routes = {}
        self.processed = set()
        self.stage = {}
        self.birth = {}
        self.cursor = 0
        self.inflight = {}

    def __call__(self, env):
        for event in env.events[self.cursor:]:
            if event[1] not in ("service_end","stale_arrival"):
                continue
            i = event[2]
            if i not in self.inflight:
                continue
            m,j = self.inflight.pop(i)
            if event[1]=="service_end":
                self.routes[i].popleft()
                self.stage[m] = j+1
        self.cursor=len(env.events)
        def valid(job):
            m, _ = job
            return env.bays[m] is not None and env.generation[m]==self.birth.get(m)
        for i, route in self.routes.items():
            while route and not valid(route[0]):
                route.popleft()
                self.inflight.pop(i,None)
        if not any(self.routes.values()) and not self.inflight:
            active = {m:b for m,b in enumerate(env.bays) if b is not None and (m,env.generation[m]) not in self.processed}
            if active:
                chains = {m:{"D":[2],"V":[0,2],"B":[1,0,2]}[b._scene.regime] for m,b in active.items()}
                remaining = self.timeout-sum(x["wall_seconds"] for x in self.reports)
                budget = min(remaining,3.) if env.mode=="dynamic" else remaining
                assigned,report = solve(env,chains,max(0.,budget),self.scratch)
                self.reports.append(report)
                self.chains = chains
                self.processed.update((m,env.generation[m]) for m in active)
                self.stage = dict.fromkeys(active,0)
                self.birth = {m:env.generation[m] for m in active}
                self.routes = {i:deque(j for _,j in sorted((t,j) for j,(r,t) in assigned.items() if r==i))
                               for i in range(env.n)}
        commands={}
        for i, queue in self.routes.items():
            if not queue or env.state[i]!=0 or i in self.inflight:
                continue
            m,j=queue[0]
            k=self.chains[m][j]
            if self.stage[m]==j and env.action_mask(i)[m,k]:
                commands[i]=(m,k)
                self.inflight[i]=(m,j)
        return commands

