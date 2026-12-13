#!/usr/bin/env python3
"""Symbolic and finite-model checks for CORAL 2.0. Run with Python, NumPy and SymPy."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from heapq import heappop, heappush
from itertools import combinations, count, product
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import sympy as sp


HERE = Path(__file__).resolve().parent
SEED = 20261202


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def factor(p0, bet, score):
    return (1 - bet) / (1 - p0) + score * (bet - p0) / (p0 * (1 - p0))


def check_exact_closure():
    """Two sweeps, three cells, all compatible true worlds and evidence extensions."""
    closures = 0
    for sweeps in combinations(range(1, 8), 2):
        for world, seen, later in product(range(8), repeat=3):
            old, new = world & seen, world & (seen | later)
            blocked = [bool(sweep & old) for sweep in sweeps]
            check(all(not b or sweep & new for b, sweep in zip(blocked, sweeps)), "lost witness")
            if all(blocked):
                closures += 1
                compatible = [other for other in range(8) if other & seen == old]
                # +2 for feasible grasps, -1 otherwise, and 0 for abstention.
                best = max([0] + [sum(2 if not other & sweep else -1 for other in compatible)
                                  for sweep in sweeps])
                check(best == 0 and all(sweep & new for sweep in sweeps), "direct VOI at closure")
    return closures


def ville_tree(horizon):
    """Exact masses for a clear sweep and a correlated companion, with adaptive bets."""
    p0, alpha = Fraction(1, 3), Fraction(1, 4)
    mass = Counter()

    def visit(t, previous, wealth, companion, hit, closed, probability):
        if t == horizon:
            mass["total"] += probability
            mass["cross"] += probability * hit
            mass["family"] += probability * closed
            return
        bet = Fraction(1) if previous else Fraction(2, 3)
        hit_rate = Fraction(1, 6) if previous else p0
        for bit, chance in ((0, 1 - hit_rate), (1, hit_rate)):
            updated = wealth * factor(p0, bet, bit)
            # The other sweep need not satisfy the clear-sweep null.
            other_bit = (1 - bit) if t < 2 else 1
            other = companion * factor(p0, Fraction(2, 3), other_bit)
            visit(t + 1, bit, updated, other, hit or updated >= 1 / alpha,
                  closed or min(updated, other) >= 1 / alpha, probability * chance)

    visit(0, 0, Fraction(1), Fraction(1), False, False, Fraction(1))
    check(mass["total"] == 1 and 0 < mass["family"] <= mass["cross"] <= alpha,
          "finite-horizon Ville bound")
    return mass


def check_e_process(rng):
    p0, bet, x, mu, fraction_bet, shortfall = sp.symbols("p0 beta x mu b r", real=True)
    affine = factor(p0, bet, x)
    mean = (1 - mu) * affine.subs(x, 0) + mu * affine.subs(x, 1)
    identities = {
        "nonnegative interpolation": affine - ((1 - x) * (1 - bet) / (1 - p0) + x * bet / p0),
        "affine expectation": mean - affine.subs(x, mu),
        "mean minus one": mean - 1 - (bet - p0) * (mu - p0) / (p0 * (1 - p0)),
        # b,r in [0,1] parametrize all beta >= p0 and 0 <= mu <= p0.
        "nonnegative mean slack": (1 - mean).subs(
            {bet: p0 + fraction_bet * (1 - p0), mu: p0 * (1 - shortfall)}) - fraction_bet * shortfall,
    }
    for name, difference in identities.items():
        check(sp.factor(difference) == 0, name)

    grid = 0
    for p in np.linspace(0.02, 0.98, 17):
        for b in np.linspace(p, 1, 13):
            for score in np.linspace(0, 1, 17):
                check(factor(p, b, score) >= 0, "negative factor")
                # Random variable equal to score or 0; mean <= p, including fractional scores.
                prob = min(1, p / score) if score else 1
                expected = prob * factor(p, b, score) + (1 - prob) * factor(p, b, 0)
                check(expected <= 1 + 2e-14, "fractional-score expectation")
                grid += 1

    horizon, trials = 10, 40000
    exact = ville_tree(horizon)
    previous = np.zeros(trials, dtype=bool)
    wealth = np.ones(trials)
    companion = np.ones(trials)
    hit = np.zeros(trials, dtype=bool)
    closed = np.zeros(trials, dtype=bool)
    for step in range(horizon):
        bit = rng.random(trials) < np.where(previous, 1 / 6, 1 / 3)
        wealth *= np.where(bit, np.where(previous, 3, 2), np.where(previous, 0, 0.5))
        other_bit = ~bit if step < 2 else np.ones(trials, dtype=bool)
        companion *= np.where(other_bit, 2, 0.5)
        hit |= wealth >= 4
        closed |= np.minimum(wealth, companion) >= 4
        previous = bit
    for event, empirical in (("cross", hit.mean()), ("family", closed.mean())):
        # Fixed-seed MC diagnostic against exact tree; the exact tree tests the inequality.
        check(abs(empirical - float(exact[event])) <= 0.015, "MC versus exact " + event)
    # Perfectly dependent family of clear sweeps: a single Bernoulli(p) bet of 1.
    # The simultaneous-crossing probability is p regardless of the number of copies.
    p = Fraction(1, 5)
    for size in (1, 2, 13, 64):
        crossing = sum(m for bit, m in ((0, 1-p), (1, p))
                       if min(factor(p, 1, bit) for _ in range(size)) >= 1 / p)
        check(crossing == p, "one-step sharp family risk")
    return {"sympy_identities": list(identities), "grid_cases": grid,
            "closed_passive_extensions": check_exact_closure(), "tree_depth": horizon,
            "tree_leaves": 2**horizon, "alpha": 0.25, "exact_single_crossing": str(exact["cross"]),
            "exact_family_crossing": str(exact["family"]), "monte_carlo_traces": trials,
            "monte_carlo_single_hits": int(hit.sum()), "monte_carlo_family_hits": int(closed.sum()),
            "sharp_family_sizes": [1, 2, 13, 64]}


def transcript_law(true_patch, overwrite):
    """Generate depth/label/missing transcripts; a policy uses earlier observations to choose rays."""
    surfaces = (true_patch, 0, 1)  # Two other surfaces have unaffected semantics.
    visible = ((0, 3), (1, 8), (0, 5), (2, 7))  # Surface ID and measured depth in each view.
    histories = {(): Fraction(1)}
    for step in range(4):
        extended = {}
        for history, mass in histories.items():
            last_label = history[-1][2] if history else 0
            view = (step + last_label + 1) % 4 if history else 0
            surface, depth = visible[view]
            predicted = 1 if surface == 0 and overwrite else surfaces[surface]
            for obs_depth, label, prob in ((depth, predicted, Fraction(3, 4)),
                                           (depth, 1 - predicted, Fraction(1, 8)),
                                           (0, -1, Fraction(1, 8))):
                extended[history + ((view, obs_depth, label),)] = mass * prob
        histories = extended
    check(sum(histories.values()) == 1, "transcript mass")
    return histories


def check_risk(rng):
    tables, saturated = 1000, 0
    for index in range(tables):
        delta, alpha, on_loss, multiplier = (
            Fraction(int(v), 1000) for v in rng.integers(0, 1001, 4))
        if index % 10 == 0:
            on_loss, multiplier = 1, 1
        on_retain = multiplier * alpha
        joint = [[delta * on_loss, delta * (1 - on_loss)],
                 [(1 - delta) * on_retain, (1 - delta) * (1 - on_retain)]]
        check(sum(map(sum, joint)) == 1 and min(joint[0] + joint[1]) >= 0, "joint table")
        actual = joint[0][0] + joint[1][0]
        bound = delta + (1 - delta) * alpha
        check(bound - actual == delta * (1 - on_loss) + (1 - delta) * (alpha - on_retain)
              and actual <= bound, "risk decomposition")
        saturated += actual == bound

    mislabeled, genuine = transcript_law(0, True), transcript_law(1, False)
    check(mislabeled == genuine and genuine != transcript_law(0, False), "visual identification control")
    kl = sum(sp.Rational(mass) * sp.log(sp.Rational(mass / genuine[key]))
             for key, mass in mislabeled.items())
    check(kl == 0, "KL divergence")
    # Exhaustively verify majority and the probability of no inter-view contradiction.
    semantic_cases = 0
    for support in range(1, 9):
        for q in (Fraction(1, 20), Fraction(1, 5), Fraction(9, 20)):
            majority = agree = Fraction(0)
            for bits in product((0, 1), repeat=support):
                flips = sum(bits)
                mass = q**flips * (1-q)**(support-flips)
                if flips * 2 >= support:
                    majority += mass
                if flips in (0, support):
                    agree += mass
            check(majority**2 <= (4*q*(1-q))**support, "majority bound")
            check(agree == q**support + (1-q)**support, "agreement formula")
            semantic_cases += 1
    return {"exact_random_joint_tables": tables, "attained_bound": saturated,
            "majority_and_patch_models": semantic_cases, "adaptive_view_depth": 4,
            "distinct_visual_transcripts": len(genuine), "KL_divergence_nats": int(kl),
            "uncorrupted_target_distinguishable": True}


def powerset(items):
    return [frozenset(part) for size in range(len(items) + 1) for part in combinations(items, size)]


def decisive_views(blocks, corridor, weighted):
    unknown = set.union(*blocks)
    available = list(blocks)
    for step in range(1, len(blocks) + 1):
        chosen = max(available, key=lambda cells: len(cells & unknown & (corridor if weighted else unknown)))
        available.remove(chosen)
        unknown -= chosen
        if not unknown & corridor:  # Each nonempty corridor reveal here resolves its complete sweep.
            return step
    raise AssertionError("no decisive observation")


def check_views(rng):
    subsets = powerset(range(5))
    marginal_cases = greedy_cases = 0
    for _ in range(30):
        masks = [set(np.flatnonzero(rng.random(9) < 0.45)) for _ in range(5)]
        weights = rng.integers(0, 7, size=9)
        gains = {views: sum(int(weights[u]) for u in set().union(*(masks[v] for v in views)))
                 for views in subsets}
        check(gains[frozenset()] == 0, "normalization")
        for small in subsets:
            for large in subsets:
                if small <= large:
                    for v in set(range(5)) - large:
                        first = gains[small | {v}] - gains[small]
                        second = gains[large | {v}] - gains[large]
                        check(first >= second >= 0, "diminishing returns")
                        marginal_cases += 1
        chosen = frozenset()
        for k in range(1, 6):
            v = max(set(range(5)) - chosen, key=lambda candidate: gains[chosen | {candidate}])
            chosen |= {v}
            optimum = max(gains[views] for views in subsets if len(views) <= k)
            check(k**k * gains[chosen] >= (k**k - (k-1)**k) * optimum, "greedy factor")
            greedy_cases += 1

    cells = set(range(3))
    possible_sweeps = powerset(cells)[1:]
    resolution_cases = 0
    for sweeps in combinations(possible_sweeps, 3):
        for state in product((-1, 0, 1), repeat=3):  # Unknown, free, blocked.
            unknown = {u for u in cells if state[u] == -1}
            blocked = {u for u in cells if state[u] == 1}
            ambiguous = [s for s in sweeps if not s & blocked and s & unknown]
            for u in unknown:
                incidence = sum(u in sweep for sweep in ambiguous)
                last = sum(sweep & unknown == {u} for sweep in ambiguous)
                remaining = unknown - {u}
                outcomes = []
                for true_bit in (0, 1):
                    new_hits = blocked | ({u} if true_bit else set())
                    count_after = sum(bool(s & remaining) and not (s & new_hits) for s in sweeps)
                    outcomes.append(len(ambiguous) - count_after)
                check(outcomes == [last, incidence], "binary class transitions")
                for p in (Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(1)):
                    check((1-p)*outcomes[0] + p*outcomes[1] == p*incidence + (1-p)*last,
                          "resolution expectation")
                    resolution_cases += 1
    separation_cases = 0
    for c, distractors in product(range(1, 10), range(1, 16)):
        corridor = set(range(c))
        size = c + (c + 1)*distractors
        blocks = [set(range(i, i + c + 1)) for i in range(c, size, c + 1)] + [corridor]
        ig = decisive_views(blocks, corridor, False)
        cdg = decisive_views(blocks, corridor, True)
        check(ig == distractors + 1 and cdg == 1 and 2*c*ig >= size*cdg, "separation")
        separation_cases += 1

    switches = set()
    # Common coordinate maximum, including a tie and coordinatewise strict competitors.
    profiles = np.array([[7, 8], [7, 8], [7, 1], [2, 8], [3, 3]], dtype=int)
    near = np.array([[1000, 999], [999, 1000]], dtype=int)
    for _ in range(500):
        prices = rng.integers(1, 10001, 2)
        scores = profiles @ prices
        check(set(np.flatnonzero(scores == scores.max())) == {0, 1}, "exact price invariance")
        near_scores = near @ prices
        check(near_scores.max() - near_scores[0] <= sum(prices), "epsilon regret")
        switches.add(int(np.argmax(near_scores)))
    check(switches == {0, 1}, "epsilon need not preserve argmax")
    # A third entropy term can reverse the two-channel winner.
    base = np.array([1.1, 1.0]) + np.array([1.1, 1.0])
    check(np.argmax(base) == 0 and np.argmax(base + 0.2*np.array([0, 2])) == 1, "entropy channel")
    return {"diminishing_returns_comparisons": marginal_cases, "greedy_vs_optimal": greedy_cases,
            "binary_resolution_cases": resolution_cases, "decisive_view_instances": separation_cases,
            "random_positive_price_pairs": 500, "epsilon_profiles_each_win": True,
            "entropy_term_reversal": True}


@dataclass
class PushModel:
    rows: np.ndarray         # [corridor, object]
    eligible: np.ndarray     # no wall or permanent blocker
    conflict: np.ndarray     # [prerequisite, moving object, direction]
    valid: np.ndarray        # static geometry admits the stroke
    cost: np.ndarray


def minimum_plan(model):
    objects, directions = model.valid.shape
    goals = set()
    for eligible, row in zip(model.eligible, model.rows):
        if eligible and np.count_nonzero(row) == 1:
            goals.add(int(row.argmax()))
    degree = model.conflict.sum(axis=0)
    only = model.conflict.argmax(axis=0)  # Used solely when degree is one.
    free = {}
    for j, d in product(range(objects), range(directions)):
        if model.valid[j, d] and degree[j, d] == 0:
            cost = int(model.cost[j, d])
            if j not in free or cost < free[j][0]:
                free[j] = (cost, (j, d))
    best, plan = math.inf, ()
    for j, d in product(sorted(goals), range(directions)):
        if not model.valid[j, d] or degree[j, d] > 1:
            continue
        price, steps = int(model.cost[j, d]), ((j, d),)
        if degree[j, d] == 1:
            prerequisite = only[j, d]
            if prerequisite not in free:
                continue
            extra, first_step = free[prerequisite]
            price += extra
            steps = (first_step,) + steps
        if price < best:
            best, plan = price, steps
    return best, plan


def physical_step(model, removed, stroke):
    """Transition in the observed removal model, independently of predecessor counts."""
    j, d = stroke
    if j in removed or not model.valid[j, d]:
        return None
    if any(model.conflict[l, j, d] for l in range(len(model.valid)) if l not in removed):
        return None
    return removed | {j}


def exhaustive_push(model):
    rows = [set(np.flatnonzero(row)) for allowed, row in zip(model.eligible, model.rows) if allowed]
    goals = [row for row in rows if len(row) == 1]
    actions = list(np.ndindex(model.cost.shape))
    best = [math.inf, math.inf]

    def extend(removed, total, depth):
        for action in actions:
            after = physical_step(model, removed, action)
            if after is None:
                continue
            price = total + int(model.cost[action])
            if any(goal <= after for goal in goals):
                best[depth] = min(best[depth], price)
            if depth == 0:
                extend(after, price, 1)

    extend(set(), 0, 0)
    return best


def check_pushes(rng):
    outcomes = Counter()
    for case in range(500):
        objects = int(rng.integers(1, 8))
        directions = int(rng.integers(1, 7))
        rows = rng.random((int(rng.integers(1, 10)), objects)) < rng.uniform(0.12, 0.8)
        for row in rows:  # A closed eligible corridor starts with at least one witnessed blocker.
            if not row.any():
                row[rng.integers(objects)] = True
        eligible = rng.random(len(rows)) < 0.8
        conflict = rng.random((objects, objects, directions)) < rng.uniform(0.1, 0.85)
        for j in range(objects):
            conflict[j, j, :] = False
        valid = rng.random((objects, directions)) < 0.85
        costs = rng.integers(0, 11, size=valid.shape)
        model = PushModel(rows, eligible, conflict, valid, costs)
        price, plan = minimum_plan(model)
        one_step, two_steps = exhaustive_push(model)
        check(price == min(one_step, two_steps), f"depth-two optimum at case {case}")
        if plan:
            removed = set()
            for action in plan:
                removed = physical_step(model, removed, action)
                check(removed is not None, f"unexecutable returned plan at {case}")
            check(any(ok and row.sum() == 1 and set(np.flatnonzero(row)) <= removed
                      for ok, row in zip(eligible, rows)), "returned plan misses singleton")
            check(sum(int(costs[step]) for step in plan) == price, "witnessed optimum price")
        else:
            check(price == math.inf, "empty plan on closed bay")
        if price == math.inf:
            outcomes["no_solution"] += 1
        elif one_step == math.inf:
            outcomes["two_steps_required"] += 1
        elif price < one_step:
            outcomes["two_cheaper_than_direct"] += 1
        else:
            outcomes["direct_is_optimal"] += 1

        # Independent removal oracle also admits rows with several blockers.
        obj_cost = rng.integers(0, 11, objects)
        eligible_rows = [set(np.flatnonzero(row)) for ok, row in zip(eligible, rows) if ok]
        scan = min((sum(obj_cost[j] for j in row) for row in eligible_rows), default=math.inf)
        brute = min((sum(obj_cost[j] for j in chosen) for chosen in powerset(range(objects))
                     if any(row <= chosen for row in eligible_rows)), default=math.inf)
        check(scan == brute, "independent row scan")
    check(len(outcomes) == 4 and sum(outcomes.values()) == 500, "push case coverage")
    return {"random_instances": 500, "independent_removal_oracles": 500, **outcomes}


@dataclass
class Bay:
    epoch: int = 0
    certificate: str = "Clear"
    busy: bool = False
    ready: int = 0


def stress_trace(seed, guarded=True):
    """Logical-time event queue. Every start is audited against the physical change log."""
    rng = np.random.default_rng(seed)
    bays = [Bay() for _ in range(3)]
    changes = [[] for _ in bays]
    accepted = []
    queue, serial = [], count()
    stats = Counter()
    last_issued = [-1] * len(bays)
    drop_rate = (0.0, 0.15, 0.3, 0.8, 0.97)[seed % 5]

    def schedule(time, kind, bay, data=None):
        heappush(queue, (time, next(serial), kind, bay, data))

    # Every schedule presents two commands from epoch 0 in reversed issue order,
    # a locally invalid fresh command, simultaneous contenders and a valid new command.
    schedule(0, "send", 0, ("Clear", 7, True))
    schedule(1, "send", 0, ("Clear", 0, True))
    schedule(1, "send", 0, ("Clear", 0, True))
    schedule(3, "target", 0)
    schedule(4, "sense", 0, "Clear")
    schedule(5, "send", 0, ("Grasp", 0, True))
    schedule(9, "sense", 0, "Grasp")
    schedule(10, "send", 0, ("Grasp", 0, True))
    for time in range(15, 125):
        for _ in range(int(rng.integers(1, 5))):
            bay_id = int(rng.integers(len(bays)))
            event = rng.random()
            if event < 0.18:
                schedule(time, "target", bay_id)
            elif event < 0.38:
                schedule(time, "sense", bay_id, str(rng.choice(["Clear", "Grasp", "None"])))
            else:
                delay = int(rng.choice([0, 1, 2, 6, 15, 40, 90]))
                delivered = rng.random() >= drop_rate
                schedule(time, "send", bay_id, (str(rng.choice(["Clear", "Grasp"])), delay, delivered))

    def advance_epoch(time, bay_id, reason):
        bay = bays[bay_id]
        previous = bay.epoch
        bay.epoch += 1
        bay.certificate = "None"
        changes[bay_id].append((time, reason))
        check(bay.epoch == previous + 1 == len(changes[bay_id]), "nonmonotone epoch")
        stats[reason] += 1

    while queue:
        now, _, kind, bay_id, data = heappop(queue)
        bay = bays[bay_id]
        if kind == "target":
            if bay.busy:
                # Reserve the transition until the lock releases. Same-tick events serialize.
                schedule(max(now + 1, bay.ready), kind, bay_id)
            else:
                advance_epoch(now, bay_id, "new_targets")
        elif kind == "sense":
            bay.certificate = data
        elif kind == "send":
            skill, delay, delivered = data
            if delivered:
                schedule(now + delay, "arrive", bay_id, (now, bay.epoch, skill))
            else:
                stats["packets_dropped"] += 1
        elif kind == "finish":
            check(bay.busy and bay.ready == now, "invalid completion")
            if data:
                advance_epoch(now, bay_id, "displacing_pushes")
            bay.busy = False
        elif kind == "arrive":
            issue, command_epoch, skill = data
            stats["delivery_inversions"] += int(issue < last_issued[bay_id])
            last_issued[bay_id] = max(issue, last_issued[bay_id])
            stats["arrivals"] += 1
            if bay.busy:
                stats["busy_rejections"] += 1
            elif guarded and command_epoch != bay.epoch:
                stats["stale_rejections"] += 1
            elif skill != bay.certificate:
                stats["certificate_rejections"] += 1
            else:
                # Start and lock are a single queue transition. The independent audit
                # snapshot comes from the physical-event ledger, not the command gate.
                accepted.append((command_epoch, len(changes[bay_id]), skill, bay.certificate))
                bay.busy = True
                duration = 1 if now < 15 else int(rng.integers(1, 5))
                bay.ready = now + duration
                displaces = skill == "Clear" and (now < 15 or rng.random() < 0.7)
                schedule(bay.ready, "finish", bay_id, displaces)
        else:
            raise AssertionError(f"unknown event {kind}")
    stats["starts"] = len(accepted)
    stats["clear_starts"] = sum(skill == "Clear" for _, _, skill, _ in accepted)
    stats["grasp_starts"] = len(accepted) - stats["clear_starts"]
    stats["stale_starts"] = sum(epoch != truth for epoch, truth, _, _ in accepted)
    check(all(skill == cert for _, _, skill, cert in accepted), "uncertified start")
    check(all(not bay.busy and bay.epoch == len(log) for bay, log in zip(bays, changes)),
          "final physical state inconsistent")
    check(stats["arrivals"] == stats["starts"] + stats["busy_rejections"] +
          stats["stale_rejections"] + stats["certificate_rejections"], "unaccounted arrivals")
    return stats


def check_network(rng):
    combined = Counter()
    seeds = rng.integers(0, 2**31, 200)
    for seed in seeds:
        result = stress_trace(int(seed))
        check(result["stale_starts"] == 0 and result["stale_rejections"] > 0, "stale start audit")
        check(all(result[k] > 0 for k in ("clear_starts", "grasp_starts", "new_targets",
                                          "displacing_pushes", "busy_rejections", "delivery_inversions",
                                          "certificate_rejections")), "nonvacuous adversarial trace")
        combined.update(result)
    mutation = stress_trace(int(seeds[0]), guarded=False)
    check(mutation["stale_starts"] > 0, "unsafe gate mutation must fail the stale-start invariant")

    # Dispatch to direct recipients only. Compare changes in actual commitments against
    # an independent set oracle, including gains exactly at the hysteresis threshold.
    def deliver_update(recipients, route, gains, commitments):
        for robot in recipients:
            if robot in route and gains[robot] > 1:
                commitments[robot] = "reassigned"

    direct_count = 0
    for enrolled in powerset(range(5)):
        if len(enrolled) > 3:
            continue
        for route in powerset(range(5)):
            gains = (-1, 0, 1, 2, 3)
            for offset in range(5):
                commitments = ["keep"] * 5
                shifted = gains[offset:] + gains[:offset]
                deliver_update(enrolled, route, shifted, commitments)
                actual = {i for i, value in enumerate(commitments) if value == "reassigned"}
                above = {(3 - offset) % 5, (4 - offset) % 5}
                check(actual == enrolled & route & above and len(actual) <= 3, "direct eligibility")
                direct_count += 1
    commitments = ["keep"] * 6
    deliver_update({0, 1, 2}, set(range(6)), [2] * 6, commitments)
    direct = {i for i, value in enumerate(commitments) if value == "reassigned"}
    affected, frontier = set(direct), set(direct)
    links = {2: {3}, 3: {4}, 4: {5}}
    while frontier:
        frontier = set().union(*(links.get(i, set()) for i in frontier)) - affected
        affected |= frontier
    check(len(direct) == 3 and len(affected) == 6, "cascade exceeds direct cap")
    return {"traces": 200, "trace_seed_generator": "NumPy default_rng.integers(0, 2**31)",
            "bays_per_trace": 3, "random_suffix_drop_rates": [0, 0.15, 0.3, 0.8, 0.97],
            "max_command_delay_ticks": 90, **combined, "epoch_guard_removed_stale_starts": mutation["stale_starts"],
            "direct_frontier_cases": direct_count, "cascade_example_direct": len(direct),
            "cascade_example_total": len(affected)}


def main():
    suites = [
        ("P1_closure_and_sequential_evidence", check_e_process),
        ("T2_registration_and_semantics", check_risk),
        ("T3_view_selection", check_views),
        ("P4_coupled_unlocking", check_pushes),
        ("P5_epoch_leases_and_direct_repair", check_network),
    ]
    report = {"scope": "symbolic derivations and finite models of the stated assumptions",
              "python": platform.python_version(), "numpy": np.__version__, "sympy": sp.__version__,
              "platform": platform.system() + " " + platform.machine(), "seed": SEED, "results": {},
              "sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__).resolve(), HERE / "formal_proofs.md")}}
    for index, (name, suite) in enumerate(suites):
        seed = SEED + index
        try:
            evidence = suite(np.random.default_rng(seed))
        except Exception as error:
            result = {"status": "FAIL", "error": f"{type(error).__name__}: {error}"}
        else:
            result = {"status": "PASS", **evidence}
        report["results"][name] = {"seed": seed, **result}
        print(f"{name}: {result['status']}", result.get("error", ""))
    passed = sum(result["status"] == "PASS" for result in report["results"].values())
    report.update(status="PASS" if passed == len(suites) else "FAIL", suites_passed=passed,
                  suites_total=len(suites), pass_percentage=100 * passed / len(suites))
    (HERE / "theory_verification_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return int(passed != len(suites))


if __name__ == "__main__":
    sys.exit(main())



