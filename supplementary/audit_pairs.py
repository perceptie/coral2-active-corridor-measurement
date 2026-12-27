"""Audit paired outcomes in the three released simulation datasets (NumPy only).

From the release root, run python3 supplementary/audit_pairs.py --check.
Use --write to regenerate paired_results.csv. The audit computes differences
from individual records, then checks all 855 compound contrasts against the
aggregates in the same dataset. No simulation is required. CSV rows are
contrasts within a condition, always lhs minus rhs.
positive/negative/tied count signs of paired differences, not desirability.
Totals count events, nonzero counts affected bays or episodes. For interaction
these columns count net changes and episodes with a change. Percentages are
means of individual percentages (deltas in pp). To pool, divide count totals
by their matching exposure totals. Do not add arms repeated across contrasts.

Bay rows use protocol B. Each pair shares seed, regime and SKU. Binary means
are percentages, totals are counts. Exact two-sided McNemar treats bays as
independent. p_seed_flip swaps methods jointly within each seed (including
D/V/B triplets), testing the absolute sum under block sign exchangeability.
Pointwise 95% percentile intervals resample seeds within SKU (20000 draws,
97041). A zero-width interval for identical pairs does not bound future risk.
For zero V errors, the one-sided exact upper rate is 1 - 0.05**(1/n_pairs).
Rows selected by observed plans, second steps or closures are descriptive.

Price rows describe view changes on the same development beliefs under the
two recorded price vectors, comparing a given tie tolerance to zero. The
unpriced path of each bay determines its number of prefixes. Prefixes share
episodes, so there is no test on the individual beliefs. The platform-specific
projection in price_float32.json.gz is a sensitivity check only. It adds no
rows to the primary CSV.
Fleet arrays have ascending episode IDs. Average outcomes over checkpoints within each episode first.
Compound arms join on ep within fleet and sensor, even for dynamic runs whose
arrivals can differ. Interaction compares the two conditional lease effects.
Fleet and compound rows use 10000 paired draws (multinomial 120226 and index
resampling 20261203, respectively), exact two-sided conditional signed ranks
and Holm within study, contrast and metric across scenarios or network cells.
Intervals are pointwise. Neither episodes nor seeds are new across conditions.
CSV output uses 10 significant digits. Non-probability estimates with magnitude
below 5e-13 print as zero to remove floating-point cancellation noise.
"""
import argparse
import csv
import gzip
import io
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
CSV = HERE / "paired_results.csv"
FLEETS = ("SA-Het/Balanced/batch", "MA-Het/Balanced/batch", "MA-Het/Balanced/dynamic")
EPISODES = range(8000000, 8000050)
ARMS = ("baseline", "lease_only", "perc_only", "unified")
CONDITIONS = ("nominal_sync", "flip5_async", "patch5_async")
SPLITS = {
    "cal": {*range(1800000, 1800030), *range(1850000, 1850030)},
    "held": set(range(1900000, 1900100)),
    "blind": set(range(2900000, 2900050)),
    "raw": set(range(2500000, 2500150)),
    "chain": set(range(2600000, 2600060)),
}
FIELDS = """study scenario condition stratum lhs rhs metric delta_unit n_pairs n_seeds
lhs_total rhs_total lhs_nonzero rhs_nonzero lhs_mean rhs_mean delta ci95_low ci95_high
positive negative tied test p_exact p_seed_flip holm_n p_holm""".split()


def require(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent data: {context}")


def read(name):
    return json.loads((DATA / name).read_bytes())


def sign_p(values):
    """Inclusive smaller tail under independent fair signs on integer weights."""
    weights = [int(x) for x in values if x]
    target = min(sum(x for x in weights if x > 0), -sum(x for x in weights if x < 0))
    ways = [1] + [0] * target
    for w in map(abs, weights):
        for i in range(target, w - 1, -1):
            ways[i] += ways[i - w]
    return min(1.0, 2 * sum(ways) / (1 << len(weights)))


def signed_rank(d):
    """Double the average of the first and last rank of each tied group."""
    nz = d[d != 0]
    ordered = np.sort(abs(nz))
    ranks = (np.searchsorted(ordered, abs(nz), 'left') +
             np.searchsorted(ordered, abs(nz), 'right') + 1)
    return sign_p(np.where(nz > 0, ranks, -ranks))


def holm(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("test") == "signed_rank":
            groups[row["study"], row["lhs"], row["rhs"], row["metric"]].append(row)
    for key, family in groups.items():
        n = len(family)
        require(n == dict(compound=9, radio=15, main=16, blind=4, stop=8, large=4)[key[0]], key)
        adjusted = 0
        for i, row in enumerate(sorted(family, key=lambda x: x["p_exact"])):
            adjusted = max(adjusted, min(1, (n - i) * row["p_exact"]))
            row.update(holm_n=n, p_holm=adjusted)


@lru_cache(maxsize=16)
def bootstrap(study, strata=()):
    """Rows of resampling multiplicities for paired means."""
    if study == "fleet":
        return np.random.default_rng(120226).multinomial(50, [0.02] * 50, 10000)
    if study == "compound":
        indices = np.random.default_rng(20261203).integers(50, size=(10000, 50))
        n = 50
    else:
        rng = np.random.default_rng(97041)
        groups = [np.flatnonzero(np.array(strata) == s) for s in sorted(set(strata))]
        indices = np.column_stack([rng.choice(g, size=(20000, len(g))) for g in groups])
        n = len(strata)
    return np.array([np.bincount(i, minlength=n) for i in indices], dtype=np.int16)


def interval(row, weights, values):
    draws = np.einsum("ij,j->i", weights, values) / len(values)
    row["ci95_low"], row["ci95_high"] = np.quantile(draws, [0.025, 0.975])


def contrast(study, scenario, condition, stratum, lhs, rhs, metric, a, b, unit, effect=None):
    require(a.shape == b.shape and a.ndim == 1 and len(a) > 0, (study, scenario, metric))
    require(np.isfinite(a).all() and np.isfinite(b).all(), (study, scenario, metric))
    if effect is None:
        effect = a - b
    else:
        require(np.allclose(effect, a - b, rtol=0, atol=1e-12), (study, scenario, metric))
    d = np.round(effect, 12)
    binary = study in ("bay", "price")
    scale = 100 if binary else 1
    row = dict(study=study, scenario=scenario, condition=condition, stratum=stratum,
               lhs=lhs, rhs=rhs, metric=metric, delta_unit=unit, n_pairs=len(d),
               n_seeds=len(d), lhs_mean=scale * a.mean(), rhs_mean=scale * b.mean(),
               delta=scale * effect.mean(), positive=np.count_nonzero(d > 0),
               negative=np.count_nonzero(d < 0), tied=np.count_nonzero(d == 0))
    if binary or unit == "count/ep":
        row.update(lhs_total=a.sum(), rhs_total=b.sum(),
                   lhs_nonzero=np.count_nonzero(a), rhs_nonzero=np.count_nonzero(b))
    if not binary:
        row.update(test="signed_rank", p_exact=signed_rank(d))
        interval(row, bootstrap("compound" if study == "compound" else "fleet"), effect)
    return row


def bay_index(data):
    index = data["episode_index"]
    columns = index["columns"]
    table = index["rows_by_stage_sensor_method_protocol"]
    design = data["metadata"]
    expected = {"/".join([stage, *cell]) for stage, cells in design["protocol_matrix"].items()
                for cell in cells}
    require(set(table) == expected and len(table) == 151, "bay design")
    require(sum(map(len, table.values())) == 37320, "bay record count")
    require(set(design["splits"]) == set(SPLITS), "bay splits")
    for stage, seeds in design["splits"].items():
        require(set(seeds) == SPLITS[stage] and len(seeds) == len(SPLITS[stage]), stage)
    keyed = {}
    for cell, records in table.items():
        stage, sensor, arm, protocol = cell.split("/")
        group = {}
        for record in records:
            require(len(record) == len(columns), cell)
            r = dict(zip(columns, record))
            key = r["seed"], r["regime"], r["sku"]
            require(key not in group, (cell, key))
            group[key] = r
        seeds = SPLITS[stage]
        if stage in ("cal", "held", "blind"):
            require(set(group) == {(s, g, "mug") for s in seeds for g in "DVB"}, cell)
        elif stage == "chain":
            require(set(group) == {(s, "B-2", "mug") for s in seeds}, cell)
        else:
            require(sorted(k[0] for k in group) == sorted(seeds), cell)
        if stage != "cal" and protocol == "B":
            keyed[stage, sensor, arm] = group
    return keyed


def bay_rows(data):
    table = bay_index(data)
    for stage, sensor, arm in sorted(table):
        if arm != "full":
            continue
        a = table[stage, sensor, arm]
        for rhs in ("no_dag", "robust", "v1", "filter", "full_no_lr", "calibrated"):
            if (stage, sensor, rhs) not in table:
                continue
            b = table[stage, sensor, rhs]
            require(a.keys() == b.keys(), (stage, sensor, rhs))
            keys = sorted(a)

            def measure(metric, predicate, subset="all", keep=lambda k: True, descriptive=False):
                selected = [k for k in keys if keep(k)]
                x, y = [np.array([predicate(method[k]) for k in selected], dtype=int)
                        for method in (a, b)]
                row = contrast("bay", stage, sensor, subset, arm, rhs, metric, x, y, "pp")
                blocks = defaultdict(list)
                for (seed, _, sku), diff in zip(selected, x - y):
                    blocks[seed, sku].append(diff)
                row["n_seeds"] = len(blocks)
                if not descriptive:
                    require(len(set(map(len, blocks.values()))) == 1, subset)
                    net = np.array([sum(v) for v in blocks.values()])
                    strata = tuple(sku for _, sku in blocks)
                    row.update(test="McNemar", p_exact=sign_p(x - y), p_seed_flip=sign_p(net))
                    interval(row, bootstrap("bay", strata), 100 * net * len(blocks) / len(x))
                return row

            def retrieved(r):
                return r["status"] == "retrieved"

            def closed(r):
                return r["first_closed"] is not None

            yield measure("retrieval", retrieved)
            if stage in ("chain", "raw"):
                if rhs == "no_dag":
                    yield measure("plan_incidence", lambda r: r["chain_plans"] > 0)
                    yield measure("second_incidence", lambda r: r["second_steps"] > 0)
                    for field in ("chain_plans", "second_steps"):
                        for flag in (True, False):
                            yield measure("retrieval", retrieved, f"full_{field}_{int(flag)}",
                                          lambda k: (a[k][field] > 0) == flag, True)
                    if stage == "raw":
                        yield measure("v_false", closed, "V", lambda k: k[1] == "V")
                        for regime in sorted({k[1] for k in keys}):
                            yield measure("retrieval", retrieved, regime, lambda k: k[1] == regime)
                continue
            yield measure("v_false", closed, "V", lambda k: k[1] == "V")
            yield measure("b_detection", closed, "B", lambda k: k[1] == "B")
            if rhs in ("robust", "full_no_lr"):
                for g in "DVB":
                    yield measure("retrieval", retrieved, g, lambda k: k[1] == g)

                def both_closed(k):
                    return k[1] == "B" and closed(a[k]) and closed(b[k])

                if any(map(both_closed, keys)):
                    yield measure("retrieval", retrieved, "B_both_closed", both_closed, True)
            if rhs == "robust":
                for key in keys:
                    r = a[key]
                    if key[1] == "V" and closed(r):
                        print(f"Full V error {stage}/{sensor} seed={key[0]} "
                              f"first_closed={r['first_closed']} first_fit_infeasible={r['anchor_infeasible']} "
                              f"clears={r['clears']} status={r['status']}")


def verify_price_scores(belief, next_view, settings):
    """Recompute all choices from the archived arrays, independently of the simulator."""
    prefix = belief["prefix"]
    local = np.array([-np.inf if x == "visited" else x for x in belief["local"]], np.float32)
    spectra = np.array(belief["spectra"], np.float32)
    require(local.shape == (13,) and spectra.shape == (13, 2), "price inputs")
    require(set(np.flatnonzero(np.isneginf(local))) == {0, *prefix}, "visited views")
    require(np.isfinite(spectra).all() and not (np.isnan(local) | np.isposinf(local)).any(),
            "nonfinite gain")
    require(np.argmax(local) == next_view, "unpriced path successor")
    require(set(belief["scores"]) == set(settings), "price settings")
    # A common maximizer of all positive-weight terms also maximizes every
    # such sum in exact arithmetic. Check this on the saved arrays only.
    both = (spectra == spectra.max(axis=0)).all(axis=1)
    common = both & (local == local.max())
    winners = {0.: np.flatnonzero(both), .2: np.flatnonzero(common)}
    first_matches = True
    for setting, (weights, fraction) in settings.items():
        # Round both products to binary32 independently before addition. A
        # fused multiply-add changes ties for some clipping-endpoint probes.
        scores = spectra[:, :1] * weights[:, 0] + spectra[:, 1:] * weights[:, 1]
        if fraction:
            scores += np.float32(fraction) * local[:, None]
        best = scores.max(axis=0)
        chosen = []
        for tolerance in (0., 1e-6, 1e-4):
            cut = best.astype(float) - tolerance * np.maximum(1., abs(best.astype(float)))
            chosen.append((scores >= cut.astype(np.float32)).argmax(axis=0).tolist())
        observed = belief["scores"][setting]
        require(chosen == observed["chosen"], (setting, "price winners"))
        options = winners[fraction]
        first_matches &= bool(options.size and all(pair == [options[0]] * 2 for pair in chosen))
        alternative = scores[chosen[0][::-1], [0, 1]]
        gap = np.max((best - alternative) / np.maximum(np.float32(1), abs(best)))
        require(float(gap) == observed["relative_gap"], (setting, "reciprocal gap"))
    return int(common.sum()), first_matches


def check_prices(price, split):
    beliefs = price["beliefs"]
    episodes = range(460110, 460116)
    require(price["dev2"] == split == [episodes.start, episodes.stop - 1],
            "development split")
    require(price["rtol"] == [0., 1e-6, 1e-4], "price tolerances")
    require(price["registered"] == [[.25, 4.], [4., .25]], "price vectors")
    require(price["log_weight_clip"] == [-2., 2.], "price limits")
    require(np.array_equal(np.array(price["clip_endpoints"], np.float32),
                           np.exp([[-2., 2.], [2., -2.]]).astype(np.float32)), "clip vectors")
    settings = {f"{tag}_F{fraction}": (np.array(price[tag], np.float32), fraction)
                for tag in ("registered", "clip_endpoints") for fraction in (0., .2)}
    paths = {}
    for slot in price["bays"]:
        key = slot["episode"], slot["bay"]
        path = slot["path"]
        require(key not in paths and 1 <= len(path) <= 6, ("unpriced path", key))
        require(all(type(v) is int and 0 < v < 13 for v in path) and len(set(path)) == len(path),
                ("unpriced views", key))
        require(len(path) == 6 or slot["cert"] or slot["closed"] or not slot["view_available"],
                ("premature stop", key))
        paths[key] = path
    require(set(paths) == {(e, b) for e in episodes for b in range(18)}, "development bays")
    expected = {(e, b, tuple(path[:i])): v for (e, b), path in paths.items()
                for i, v in enumerate(path)}
    diagnostics, indexed = {}, {}
    for r in beliefs:
        key = r["episode"], r["bay"], tuple(r["prefix"])
        require(key in expected, ("unexpected or duplicate belief", key))
        diagnostics[key] = verify_price_scores(r, expected.pop(key), settings)
        indexed[key] = r
    require(not expected, "missing beliefs")
    require(price["n_by_episode"] == {str(e): sum(len(paths[e, b]) for b in range(18))
                                      for e in episodes}, "belief counts")
    require(set(price["summary"]) == set(settings), "price summaries")
    counts = {}
    for setting in sorted(settings):
        choices = np.array([r["scores"][setting]["chosen"] for r in beliefs])
        require(choices.shape == (len(beliefs), len(price["rtol"]), 2), setting)
        switches = (choices[:, :, 0] != choices[:, :, 1]).astype(int)
        stats = price["summary"][setting]
        require(stats["n"] == len(beliefs) and stats["raw_switches"] == switches[:, 0].sum(), setting)
        require(stats["switches_by_rtol"] == dict(zip(("0", "1e-6", "1e-4"), switches.sum(axis=0))),
                setting)
        require(stats["max_relative_score_gap"] ==
                max(r["scores"][setting]["relative_gap"] for r in beliefs), setting)
        counts[setting] = switches
    return indexed, paths, diagnostics, counts


def price_rows(data):
    """Audit the two saved projections and emit only the primary comparisons."""
    price, split = data["camera_price"], data["design"]["dev2"]
    current, paths, diagnostics, counts = check_prices(price, split)
    with gzip.open(HERE / "price_float32.json.gz", "rt") as stream:
        sensitivity, paths32, diagnostics32, counts32 = check_prices(json.load(stream), split)
    require(paths == paths32 and current.keys() == sensitivity.keys(), "same unpriced paths")
    require(all(r["local"] == sensitivity[key]["local"] for key, r in current.items()),
            "same local gains")
    changes = sum(r["spectra"] != sensitivity[key]["spectra"] for key, r in current.items())
    changed_scores = sum(r["scores"] != sensitivity[key]["scores"] for key, r in current.items())
    require((changes, changed_scores) == (202, 41), "projection sensitivity")
    common, first = zip(*diagnostics.values())
    require(len(common) == 301 and min(common) > 0 and all(first), "first common maximizers")
    multiple = sum(n > 1 for n in common)
    require(multiple == 300, "multiple common maximizers")
    visited = frontal = different = 0
    for key, r in current.items():
        scores = r["scores"]
        # first=True above verifies both vectors and all tolerances, for
        # both price settings, against the first maximizer of active terms.
        probe = scores["registered_F0.0"]["chosen"][0][0]
        selected = scores["registered_F0.2"]["chosen"][0][0]
        e, b, prefix = key
        require(selected == paths[e, b][len(prefix)], ("local successor", key))
        was_visited = probe in {0, *prefix}
        require((probe != selected) == was_visited, ("zero-local change", key))
        different += probe != selected
        visited += was_visited
        frontal += probe == 0
    require((different, visited, frontal) == (192, 192, 141), "zero-local choices")
    require(all(not values.any() for values in counts.values()), "primary switches")
    raw = {"registered_F0.2": 33, "registered_F0.0": 36,
           "clip_endpoints_F0.2": 37, "clip_endpoints_F0.0": 37}
    for setting, n in raw.items():
        require(counts32[setting].sum(axis=0).tolist() == [n, 0, 0], ("sensitivity", setting))
    common32 = sum(n > 0 for n, _ in diagnostics32.values())
    require(common32 == 289, "sensitivity common maximizers")
    shared_after_switch = 0
    for record in sensitivity.values():
        choices = record["scores"]["registered_F0.2"]["chosen"][0]
        if choices[0] == choices[1]:
            continue
        terms = np.asarray(record["spectra"], dtype=np.float32)
        local = np.asarray([-np.inf if x == "visited" else x for x in record["local"]], dtype=np.float32)
        common_view = (terms == terms.max(axis=0)).all(axis=1) & (local == local.max())
        scores = np.asarray([terms[:,0]*np.float32(w) + terms[:,1]*np.float32(v)
                            + np.float32(.2)*local for w,v in price["registered"]])
        require(scores.argmax(axis=1).tolist() == choices, "first tied camera")
        optimal = (scores == scores.max(axis=1,keepdims=True)).all(axis=0)
        shared_after_switch += int((common_view & optimal).any())
    require(shared_after_switch == 25, "common optimum after a switch")
    print(f"Of 33 strict float32 switches, {shared_after_switch} keep a common optimum at both prices.")
    print(f"Ordered price projection: all {len(common)} beliefs have a common maximum of both channels and local "
          f"gain, {multiple} have multiple. All choices match the first common maximizer of "
          f"their active terms. Zero local weight changes {different} selections, "
          f"all to visited views, including {frontal} to view 0.")
    print(f"Float32 projection sensitivity only: identical paths and local gains, "
          f"{changes} changed spectra, {changed_scores} changed scores, "
          f"{common32} common maxima. Registered switches with local weight 0.2 "
          f"at the three tolerances: {counts32['registered_F0.2'].sum(axis=0).tolist()}.")
    for setting, switches in counts.items():
        for j, rtol in enumerate(price["rtol"][1:], 1):
            row = contrast("price", "development", setting, "all", f"rtol={rtol:g}", "rtol=0",
                           "view_switch", switches[:, j], switches[:, 0], "pp")
            row["n_seeds"] = len(price["n_by_episode"])
            yield row


def unit(metric):
    if metric.endswith("_pct"):
        return "pp"
    return {"throughput": "items/min", "direct_max_robots": "robots"}.get(metric, "count/ep")


def fleet_rows(data):
    """The radio matrix excludes the separate scale runs."""
    design = data["design"]
    require(design["heldout"] == [EPISODES.start, EPISODES.stop - 1], "fleet episode IDs")
    require(design["blind"] == [9000000, 9000049], "blind fleet episode IDs")
    naive, global_replan = "Naive-Async", "Global-Replan-Async"
    pairs = [(name, naive) for name in ("Loose", "Balanced", "Strict", global_replan)]
    pairs.append(("Balanced", global_replan))
    for study, methods in (("radio", pairs), ("stop", [("Stop", "Shadow")]),
                           ("large", [("PreciseHedge", "DetPipe")]),
                           ("main", [("PipeMatch", "CORAL-v1")]),
                           ("blind", [("PipeMatch", "CORAL-v1")])):
        cells = data["raw"][study]
        require(cells.keys() == design["scenarios"][study].keys(), study)
        metrics = ["throughput"]
        if study == "radio":
            leases = [arms[m] for arms in cells.values() for m in ("Loose", "Balanced", "Strict")]
            updates = sum(sum(x["net_updates"][0]) for x in leases)
            direct = sum(sum(x["direct_robot_updates"][0]) for x in leases)
            peak = max(max(x["direct_revision_max_robots"][0]) for x in leases)
            cascade = max(max(x["cascaded_revision_max_pct"][0]) for x in leases)
            print(f"Leases: {direct} direct robot revisions over {updates} source updates, "
                  f"max direct {peak} robots, max cascade {cascade:g}% of fleet")
            metrics += ["physical_starts", "stale_executions", "stale_linked_collisions_instabilities",
                        "all_collisions_instabilities", "revisions_per_episode", "awar_pct",
                        "direct_revision_radius_pct", "cascaded_revision_radius_pct"]
        for cell, arms in sorted(cells.items()):
            scenario, _, condition = cell.partition("@")
            for lhs, rhs in methods:
                for metric in metrics:
                    arrays = []
                    for method in (lhs, rhs):
                        x = np.array(arms[method][metric], dtype=float)
                        n = len(design["weights"].get(method, [0]))
                        require(x.shape == (n, 50), (cell, method, metric))
                        arrays.append(x.mean(axis=0))
                    yield contrast(study, scenario, condition, "all", lhs, rhs, metric,
                                   *arrays, unit(metric))


def compound_rows(data, fleet):
    """Validate per-episode exposures before comparing the four arms."""
    design = data["design"]
    require(sorted(design["seeds"]) == list(EPISODES), "compound episode IDs")
    require(tuple(data["arm_order"]) == ARMS, "compound arms")
    metrics = data["paired_metric_order"]
    require(len(metrics) == 19 and set(metrics) == {
        "throughput", "completed_items", "arrived_bays", "v_false", "v_count",
        "physical_starts", "stale_executions", "stale_linked_events",
        "all_collisions_instabilities", "revisions_per_episode", "net_updates",
        "retrieval_pct", "v_false_pct", "stale_start_pct", "awar_pct",
        "direct_revision_radius_pct", "cascaded_revision_radius_pct",
        "direct_max_robots", "cascaded_revision_max_pct",
    }, "compound metrics")
    pairs = (("unified", "baseline"), ("perc_only", "baseline"),
             ("unified", "perc_only"), ("lease_only", "baseline"),
             ("unified-perc_only", "lease_only-baseline"))
    require(data["contrast_coefficients"] == {
        "unified_minus_baseline": [-1, 0, 0, 1],
        "perc_only_minus_baseline": [-1, 0, 1, 0],
        "unified_minus_perc_only": [0, 0, -1, 1],
        "lease_only_minus_baseline": [-1, 1, 0, 0],
        "interaction": [1, -1, -1, 1],
    }, "compound definitions")
    records = {}
    for r in data["episodes"]:
        sc, sensor, arm, ep = (r[k] for k in ("sc", "sensor", "arm", "ep"))
        key = sc, sensor, arm, ep
        require(sc in FLEETS and sensor in CONDITIONS and arm in ARMS and ep in EPISODES, key)
        require(key not in records, key)
        for metric, num, den, scale in (
                ("retrieval_pct", "completed_items", "arrived_bays", 100),
                ("v_false_pct", "v_false", "v_count", 100),
                ("stale_start_pct", "stale_executions", "physical_starts", 100),
                ("awar_pct", "wasted_bits", "dispatched_bits", 100),
                ("direct_revision_radius_pct", "direct_robot_updates", "net_updates", 100 / 9),
                ("cascaded_revision_radius_pct", "cascaded_robot_updates", "net_updates", 100 / 9),
                ("throughput", "completed_items", "makespan", 60)):
            require(r[den] > 0 and abs(r[metric] - scale * r[num] / r[den]) < 1e-10,
                    (key, metric))
        if sensor == "nominal_sync" and arm in ("baseline", "lease_only"):
            method = "Naive-Async" if arm == "baseline" else "Balanced"
            raw = fleet["raw"]["radio"][sc + "@0s/0%"][method]
            for metric in ("throughput", "physical_starts", "stale_executions",
                           "all_collisions_instabilities", "revisions_per_episode"):
                require(r[metric] == raw[metric][0][ep - EPISODES.start], (key, metric))
        records[key] = [r[m] for m in metrics]
    require(len(records) == len(FLEETS) * len(CONDITIONS) * len(ARMS) * len(EPISODES),
            "compound record count")
    for sc in FLEETS:
        for sensor in CONDITIONS:
            by_arm = {arm: np.array([records[sc, sensor, arm, ep] for ep in EPISODES])
                      for arm in ARMS}
            by_arm["unified-perc_only"] = by_arm["unified"] - by_arm["perc_only"]
            by_arm["lease_only-baseline"] = by_arm["lease_only"] - by_arm["baseline"]
            # Match the declared baseline, lease, perception, unified order
            # before the 12-decimal rounding used to assign tied ranks.
            interaction = (by_arm["baseline"] - by_arm["lease_only"]
                           - by_arm["perc_only"] + by_arm["unified"])
            for lhs, rhs in pairs:
                for j, metric in enumerate(metrics):
                    yield contrast("compound", sc, sensor, "all", lhs, rhs, metric,
                                   by_arm[lhs][:, j], by_arm[rhs][:, j], unit(metric),
                                   interaction[:, j] if lhs == "unified-perc_only" else None)


def check_compound(rows, data):
    """Compare the independent episode audit to all 95 families in the release."""
    seen = set()
    for row in rows:
        if row["study"] != "compound":
            continue
        name = ("interaction" if row["lhs"] == "unified-perc_only" else
                f"{row['lhs']}_minus_{row['rhs']}")
        key = row["scenario"], row["condition"], name, row["metric"]
        require(key not in seen, key)
        seen.add(key)
        cell = data["cells"][row["scenario"]][row["condition"]]
        ref = cell["contrasts"][name][row["metric"]]
        require(row["holm_n"] == ref["family_n"] == 9, key)
        require(row["positive"] + row["negative"] == ref["nonzero_pairs"], key)
        for field in ("p_exact", "p_holm"):
            require(row[field] == ref[field], (key, field))
        for field, value in (("delta", ref["mean"]), ("ci95_low", ref["ci95"][0]),
                             ("ci95_high", ref["ci95"][1])):
            require(math.isclose(row[field], value, rel_tol=1e-12, abs_tol=1e-12), (key, field))
    require(len(seen) == data["audit"]["tests"] == 855, "compound audit")
    require(data["audit"]["holm_families"] == 95, "compound families")


def render(rows):
    def fmt(key, value):
        if isinstance(value, (float, np.floating)):
            if not key.startswith("p_") and abs(value) < 5e-13:
                return "0"
            return format(float(value), ".10g")
        return value

    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: fmt(k, v) for k, v in row.items()})
    return stream.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="regenerate the CSV next to this script")
    mode.add_argument("--check", action="store_true", help="verify the CSV without writing (default)")
    args = parser.parse_args()
    fleet = read("fleet_async_scaling.json")
    compound = read("compound_stress_3fleet.json")
    rows = list(bay_rows(read("single_bay_metrology.json")))
    rows.extend(price_rows(fleet))
    rows.extend(fleet_rows(fleet))
    rows.extend(compound_rows(compound, fleet))
    holm(rows)
    check_compound(rows, compound)
    print(f"Verified {len(fleet['camera_price']['beliefs'])} price prefixes "
          "and all 855 compound contrasts.")
    output = render(rows)
    if args.write:
        CSV.write_bytes(output)
    elif not CSV.exists() or CSV.read_bytes() != output:
        raise SystemExit(f"{CSV.name} missing or different. Review the inputs before using --write.")
    print(f"{'Wrote' if args.write else 'Verified'} {CSV.name} ({len(rows)} paired contrasts).")


if __name__ == "__main__":
    main()
