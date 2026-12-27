"""Independent serialized-file checks, including a second exact signed-rank implementation."""
import argparse
from pathlib import Path
from itertools import product
import re
import archive
import check_inputs
import design
import json,hashlib,math
from collections import Counter,defaultdict
import numpy as np
BASE=Path(__file__).resolve().parent
J=BASE/'meas_m2_fleet_async.json'
WEIGHT_SEEDS = [101, 202, 303]
TRAIN_SEEDS = WEIGHT_SEEDS + [404, 505]
HELD = range(8000000, 8000050)
CUTOFF = 20000
TIMING = {'latency_mean_ms', 'latency_p95_ms', 'dispatch_s_per_episode',
          'compute_with_posterior_ms', 'decision_over_1ms_pct', 'batch_mean_ms',
          'batch_p95_ms', 'compute_ms_per_decision', 'match_avg_ms', 'decision_p95_ms'}


def trace_key(row):
    """Validate an actual keyed uncapped record, before resolving its trace file."""
    seed, ep = row['train_seed'], row['ep']
    assert type(seed) is int and seed in WEIGHT_SEEDS and type(ep) is int and ep in HELD
    assert row['method'] == 'HybMatch-uncapped' and row['sc'] == 'SA-Het/Balanced/batch'
    assert (row['n'], row['m']) == (36, 96)
    n = row['decisions']
    assert type(n) is int and 0 < n <= CUTOFF
    assert type(row['censored']) is bool and row['censored'] == (n == CUTOFF)
    assert row['latency_mean_ms'] > 0 and row['latency_p95_ms'] > 0
    assert row['physical_starts'] >= 0
    prefix = {'clock_s', 'retrieved_at_censoring', 'arrived_at_censoring', 'revisions', 'limit_decisions'}
    endpoint = {'retrieved', 'arrived', 'throughput', 'makespan', 'retrieval_pct', 'retrieval_rate',
                'awar', 'awar_pct', 'revisions_per_episode'}
    if row['censored']:
        assert prefix <= row.keys() and not endpoint.intersection(row)
        assert row['limit_decisions'] == CUTOFF and 0 <= row['clock_s'] < 90.
        assert 0 <= row['retrieved_at_censoring'] <= row['arrived_at_censoring'] == 96
        assert row['revisions'] >= 0
    else:
        assert endpoint <= row.keys() and not prefix.intersection(row)
        assert 0 <= row['retrieved'] <= row['arrived'] == 96 and 0 < row['makespan'] <= 90.
        assert row['spatial_factor'] == 1 and row['revisions_per_episode'] >= 0
        assert row['retrieved'] == 96 or row['makespan'] == 90.
        assert abs(row['throughput'] - 60*row['retrieved']/row['makespan']) < 1e-9
        assert row['retrieval_rate'] == row['retrieved']/96
        assert row['retrieval_pct'] == 100*row['retrieval_rate'] and row['awar_pct'] == 100*row['awar']
    t = row['trace']
    assert t['path'] == f'traces/{ep}_{seed}.npz'
    assert re.fullmatch('[0-9a-f]{64}', t['sha256'])
    assert 0 <= t['sub_us'] <= t['sub_ms'] and 0 <= t['zero'] < n
    assert t['zero'] + t['sub_ms'] <= n
    assert 0 < t['min_positive_s'] <= 90 and 0 <= t['median_s'] <= 90
    assert 0 <= t['sub_ms_aba'] <= t['sub_ms_edge_changes'] <= 36*t['sub_ms']
    return seed, ep


def check_clock(clock, manifest):
    assert clock['limit_dispatches'] == CUTOFF
    records = clock['records']
    keys = [trace_key(r) for r in records]
    assert len(keys) == clock['n'] == 150 and set(keys) == set(product(WEIGHT_SEEDS, HELD))
    by = dict(zip(keys, records))
    assert set(clock['by_weight']) == set(map(str, WEIGHT_SEEDS))
    censored = {(w, e) for (w, e), r in by.items() if r['censored']}
    assert len(censored) == clock['censored']
    for w in WEIGHT_SEEDS:
        missing = [e for e in HELD if (w, e) in censored]
        done = [by[w, e]['throughput'] for e in HELD if (w, e) not in censored]
        summary = dict(n=50, completed=len(done), censored=len(missing), censored_seeds=missing)
        if done:
            summary['completed_only_throughput'] = float(np.mean(done))
        assert summary == clock['by_weight'][str(w)], w
    assert clock['historical_threshold_audit'] == archive.threshold_comparison(records)
    files = sorted(f"{r['trace']['path']} {r['trace']['sha256']}\n" for r in records)
    assert manifest == dict(count=150, sha256=hashlib.sha256(''.join(files).encode()).hexdigest())


def finite(obj):
    if isinstance(obj,dict):
        for v in obj.values():finite(v)
    elif isinstance(obj,list):
        for v in obj:finite(v)
    elif isinstance(obj,float):assert math.isfinite(obj)
    else:assert obj is not None
def exact(d):
    a=[round(float(x),12) for x in d if round(float(x),12)]
    if not a:return 1.
    vals=sorted(map(abs,a))
    # Coefficients via Python integer polynomial packing (base > 2^50).
    ranks=[vals.index(abs(y))*2+vals.count(abs(y))+1 for y in a]
    shift=56
    packed=1
    for q in ranks:packed+=packed<<(q*shift)
    plus=sum(q for q,v in zip(ranks,a) if v>0)
    cutoff=min(plus,sum(ranks)-plus)
    cnt=sum((packed>>(q*shift))&((1<<shift)-1) for q in range(cutoff+1))
    return min(1.,2*cnt/(1<<len(a)))
def verify_metadata(d):
    spec = d['design']
    assert spec['heldout'] == [8000000, 8000049] and spec['blind'] == [9000000, 9000049]
    assert spec['dev2'] == [460110, 460115] and spec['e2_params'] == design.BASE_SCHED
    assert spec['weights'] == {'CORAL-v1': TRAIN_SEEDS, 'HeteroMRTA-RL': WEIGHT_SEEDS,
                               'HybMatch': WEIGHT_SEEDS}
    assert spec['hyb_params'] == json.loads((BASE/'locked.json').read_bytes())['params']
    assert d['inference']['resamples'] == 10000 and d['inference']['rng_seed'] == 120226
    assert set(spec['scenarios']) == set(d['raw'])
    assert set(d['results']) == set(d['raw']) | {'macro'}
    for section, scenarios in d['raw'].items():
        assert set(scenarios) == set(spec['scenarios'][section]) == set(d['results'][section])
    audit = d['verification']
    assert audit['policy_cells'] == 232 and audit['weight_cells'] == 398
    assert audit['diagnostic_weight_cells'] == 3
    assert audit['missing_cells'] == audit['nonfinite_values'] == 0
    assert audit['rollouts_by_suite'] == dict(main=10000, blind=2200, stop=800, large=400,
                                              radio=3750, scale=2750, uncapped=150)
    assert audit['archive_comparison'] == archive.historical_comparison()
    archive.validate_oracle(d['mip_oracle'])
    check_inputs.verify_weights(d['environment'])
    manifest = d['source_manifests']
    for key, n in {'shards/*.json': 700, 'shards/*.npy': 700, 'traces/*.npz': 150,
                   'updates/*/*.json': 4000, 'price.json': 1, 'historical_rule.json': 1,
                   'parity.json': 1}.items():
        assert manifest[key]['count'] == n and re.fullmatch('[0-9a-f]{64}', manifest[key]['sha256'])
    check_clock(d['scale_36_unbounded_hybmatch'], manifest['traces/*.npz'])
    design.validate_price(d['camera_price'])


def compare_stats(saved, computed, path):
    """Require identical families, ranks and p-values, allowing roundoff in estimates."""
    if isinstance(computed, dict):
        assert saved.keys() == computed.keys(), path
        for k, v in computed.items():
            compare_stats(saved[k], v, path + (k,))
    elif isinstance(computed, list):
        assert len(saved) == len(computed), path
        for i, v in enumerate(computed):
            compare_stats(saved[i], v, path + (i,))
    elif isinstance(computed, float) and path[-1] not in ('p_exact', 'p_holm', 'W_plus', 'W_minus'):
        assert math.isclose(saved, computed, rel_tol=1e-12, abs_tol=1e-10), (path, saved, computed)
    else:
        assert saved == computed, (path, saved, computed)


def check_inference(d):
    """Rebuild contrasts including every training seed, macro and endpoint family."""
    import inference as stats
    tables = {sec: {sc: {name: {k: np.asarray(x) for k, x in values.items()}
                         for name, values in methods.items()} for sc, methods in cells.items()}
              for sec, cells in d['raw'].items()}
    estimates = ('throughput', 'throughput_per_robot', 'retrieved', 'retrieval_pct', 'awar_pct',
                 'revisions_per_episode', 'latency_mean_ms', 'latency_p95_ms')
    for section, cells in tables.items():
        for sc, methods in cells.items():
            for name, arrays in methods.items():
                saved = d['results'][section][sc]['methods'][name]['estimates']
                compare_stats(saved, {k: stats.estimate(arrays[k]) for k in estimates},
                              (section, sc, name, 'estimates'))
    # Independent 9 x 18 runs must agree across suites. Exclude measured host time.
    common = 'SA-Het/Balanced/batch'
    for sec, sc, names in [('main', common, ['PipeMatch', 'CORAL-v1']),
                           ('radio', common + '@3s/15%', ['Strict'])]:
        for name in names:
            left, right = tables[sec][sc][name], tables['scale']['9x18'][name]
            assert set(left) == set(right)
            for k in left.keys() - TIMING:
                assert np.array_equal(left[k], right[k]), (sec, name, k)
    macro = {}
    label = '16-scenario macro'
    assert set(d['results']['macro']) == {label}
    pooled = d['results']['macro'][label]['methods']
    assert set(pooled) == {'Rule', 'CORAL-v1', 'PipeMatch', 'DetPipe', 'HybMatch'}
    for name, row in pooled.items():
        keys = tables['main']['SA-Het/Balanced/batch']['Rule'].keys() - {'throughput_per_robot'}
        macro[name] = {k: np.mean([x[name][k] for x in tables['main'].values()], axis=0)
                       for k in keys}
        compare_stats(row['mean'], {k: float(u.mean()) for k, u in macro[name].items()}, (label, name))
        compare_stats(row['estimates'], {k: stats.estimate(u) for k, u in macro[name].items()}, (label, name))
    tables['macro'] = {label: macro}
    contrasts, growth = stats.inference(tables)
    compare_stats(d['scale_endpoint'], growth, ('scale_endpoint',))
    secondary = 0
    for sec, cells in contrasts.items():
        for sc, pairs in cells.items():
            saved = d['results'][sec][sc]['contrasts']
            compare_stats(saved, pairs, (sec, sc))
            for pair, metrics in saved.items():
                a, b = pair.split(' minus ')
                if a != 'HybMatch':
                    continue
                # Independent conditional sign counts for each actual secondary weight.
                by_seed = metrics['throughput']['by_hyb_seed']
                assert set(by_seed) == set(map(str, WEIGHT_SEEDS))
                cell = tables[sec][sc]
                for i, seed in enumerate(WEIGHT_SEEDS):
                    diff = cell[a]['throughput'][i] - cell[b]['throughput'].mean(0)
                    assert exact(np.round(diff, 12)) == by_seed[str(seed)]['p_exact']
                    secondary += 1
    assert secondary == 213
    return secondary


def check(path=J):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    d = json.loads(Path(path).read_bytes())
    finite(d)
    verify_metadata(d)
    r=d['results'];raw=d['raw']
    assert {s:len(u) for s,u in raw.items()}==dict(main=16,blind=4,large=4,stop=8,scale=5,radio=15)
    family=defaultdict(list)
    suites=Counter()
    combos=episodes=0
    for section,scenarios in raw.items():
        for sc,x in scenarios.items():
            assert set(x)==set(d['design']['scenarios'][section][sc])==set(r[section][sc]['methods'])
            for name,values in x.items():
                combos+=1
                seeds = (TRAIN_SEEDS if name=='CORAL-v1' else WEIGHT_SEEDS
                         if name.startswith('HybMatch') or name=='HeteroMRTA-RL' else [0])
                nweights=len(seeds)
                suites[section]+=50*nweights
                episodes+=50*nweights
                method=r[section][sc]['methods'][name]
                assert method['episodes']==50*nweights and method['train_seeds']==seeds
                assert set(values) == set(method['mean'])
                assert {'retrieved','arrived','throughput','retrieval_pct','awar','awar_pct',
                        'decisions','revisions_per_episode','makespan','latency_mean_ms',
                        'latency_p95_ms','dispatch_s_per_episode','throughput_per_robot'} <= values.keys()
                for k,arr in values.items():
                    m=np.asarray(arr)
                    assert m.shape==(nweights,50)
                    assert np.isclose(m.mean(),method['mean'][k],rtol=1e-12,atol=1e-10)
                completed=np.asarray(values['retrieved'])
                assert np.allclose(60*completed/values['makespan'],values['throughput'],atol=1e-9,rtol=0)
                assert np.allclose(100*completed/values['arrived'],values['retrieval_pct'],atol=1e-9,rtol=0)
                robots = int(sc.split('x')[0]) if section == 'scale' else 9
                assert np.array_equal(np.asarray(values['throughput'])/robots, values['throughput_per_robot'])
                assert np.array_equal(100*np.asarray(values['awar']), values['awar_pct'])
                calls=np.array(values['decisions'])
                assert (calls > 0).all()
                if name.endswith('-1ms'):
                    assert np.min(values['min_dispatch_gap_s']) == method['min_dispatch_gap_s'] >= .001-1e-10
                    assert calls.max() <= 90001
                assert calls.sum()==method['host_latency']['decisions']
                assert np.isclose(np.average(values['latency_mean_ms'],weights=calls),method['host_latency']['mean_ms'],rtol=1e-10)
                if section=='radio' or name=='Strict':
                    q=method['pooled']
                    n=9 if section=='radio' else int(sc.split('x')[0])
                    for f in ['physical_starts','stale_executions','stale_linked_collisions_instabilities','all_collisions_instabilities','net_updates']:
                        assert q[f]==np.sum(values[f])
                    hist = method['reach_histogram']
                    assert sum(w for _,_,w in hist) == q['net_updates']
                    assert all(0 <= a <= 3 and a <= b <= n and w > 0 for a,b,w in hist)
                    assert sum(a*w for a,_,w in hist) == q['direct_robot_updates']
                    assert sum(b*w for _,b,w in hist) == q['cascaded_robot_updates']
                    for kind in ['direct','cascaded']:
                        rate=100*np.sum(values[kind+'_robot_updates'])/(n*q['net_updates'])
                        assert abs(rate-q[kind+'_revision_radius_pct'])<1e-9
                    assert max(values['direct_revision_max_robots'][0])==q['direct_revision_max_robots']<=3
                    assert max(values['cascaded_revision_max_pct'][0])==q['cascaded_revision_max_pct']
                    if name in ['Loose','Balanced','Strict']:assert q['stale_executions']==q['stale_linked_collisions_instabilities']==0
                if name=='PreciseHedge':
                    hit=method['hit_rate']
                    assert section=='large' and hit['correct']==sum(values['hedge_hit'][0]) and hit['departures']==sum(values['hedge_depart'][0])
                    assert math.isclose(hit['estimate'],100*hit['correct']/hit['departures'])
            for pair,measures in r[section][sc]['contrasts'].items():
                a,b=pair.split(' minus ')
                for k,z in measures.items():
                    diff=np.mean(x[a][k],0)-np.mean(x[b][k],0)
                    assert math.isclose(z['delta'],diff.mean(),abs_tol=1e-10)
                    assert 0<=z['p_exact']<=z['p_holm']<=1
                    assert z['paired_ci95'][0]<=z['paired_ci95'][1]
                    if k=='throughput' or section=='large' and k=='awar_pct':
                        assert exact(np.round(diff,12))==z['p_exact'],(section,sc,pair,k)
                    if len(x[a][k])>1 or len(x[b][k])>1:assert len(z['crossed_ci95'])==2
                    family[section,pair,k].append(z)
    for members in family.values():
        h=0
        for rank,z in enumerate(sorted(members,key=lambda z:z['p_exact'])):
            h=max(h,(len(members)-rank)*z['p_exact'])
            assert min(1,h)==z['p_holm'] and z['family_n']==len(members)
    assert combos==232 and episodes==19900
    assert dict(suites, uncapped=150) == d['verification']['rollouts_by_suite']
    assert len(d['scale_endpoint'])==5
    for meth,x in d['scale_endpoint'].items():
        a,b=[np.mean(raw['scale'][n][meth]['throughput']) for n in ('6x12','36x96')]
        assert abs(b/a-x['throughput_ratio']['estimate'])<1e-12
    pooled=d['lease_matrix_counts']
    assert set(pooled) == {'all_protocols','all_leases','Loose','Balanced','Strict',
                           'Naive-Async','Global-Replan-Async'}
    for name,q in pooled.items():
        methods=['Loose','Balanced','Strict'] if name=='all_leases' else list(next(iter(raw['radio'].values()))) if name=='all_protocols' else [name]
        for k in ('physical_starts','stale_executions','stale_linked_collisions_instabilities','all_collisions_instabilities','net_updates','direct_robot_updates','cascaded_robot_updates'):
            assert q[k]==sum(sum(u[m][k][0]) for u in raw['radio'].values() for m in methods)
    assert pooled['all_protocols']['episodes'] == 3750 and pooled['all_leases']['episodes'] == 2250
    assert pooled['all_leases']['stale_executions'] == 0
    assert pooled['all_leases']['direct_revision_max_robots'] <= 3
    updates = d['verification']['source_updates_checked']
    assert updates == dict(radio=pooled['all_protocols']['net_updates'],
                           scale=sum(q['methods']['Strict']['pooled']['net_updates'] for q in r['scale'].values()))
    tr = d['scale_36_unbounded_hybmatch']['records']
    assert len(tr) + episodes == d['verification']['attempts'] == 20050
    secondary = check_inference(d)
    print('PASS', combos, 'policy cells', episodes, 'regular episodes', len(tr), 'uncapped',
          len(d['camera_price']['beliefs']), 'price beliefs', secondary, 'secondary weight contrasts')
    return d


def non_timing(row):
    return {k: v for k, v in row.items() if k not in TIMING}


def frozen_check(d, ref):
    """Optional comparison with an explicitly supplied frozen release, never an input gate."""
    assert d['design'] == ref['design']
    assert d['camera_price'] == ref['camera_price'], 'Price diagnostic changed'
    for sec, cells in d['raw'].items():
        for sc, methods in cells.items():
            for name, row in methods.items():
                other = ref['raw'][sec][sc][name]
                assert non_timing(row) == non_timing(other), (sec, sc, name)
    def keyed(clock):
        rows = {}
        for row in clock['records']:
            item = non_timing(row)
            # NPZ bytes include host timings. Simulated gaps and event counts remain in scope.
            item['trace'] = {k: v for k, v in row['trace'].items() if k != 'sha256'}
            rows[trace_key(row)] = item
        return rows
    assert keyed(d['scale_36_unbounded_hybmatch']) == keyed(ref['scale_36_unbounded_hybmatch'])
    print('PASS reference comparison of non-timing arrays, price inputs and uncapped records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', type=Path, default=J, help='Serialized fleet aggregate')
    parser.add_argument('--reference', type=Path, help='Also require non-timing agreement with a frozen release')
    parser.add_argument('--sha256', help='Optional exact SHA-256 of the aggregate, including timings')
    parser.add_argument('--summary', type=Path, help='Optional matching Markdown report')
    args = parser.parse_args()
    digest = hashlib.sha256(args.file.read_bytes()).hexdigest()
    data = check(args.file)
    if args.summary:
        md = args.summary.read_text(encoding='utf-8')
        assert digest in md and 'NaN' not in md and 'Infinity' not in md and md.count('## ') >= 8
    if args.sha256:
        assert digest == args.sha256, (args.file, digest)
    if args.reference:
        if args.reference.samefile(args.file):
            raise ValueError('Use an independent frozen file for --reference')
        frozen_check(data, check(args.reference))
    print(args.file.name, digest)
