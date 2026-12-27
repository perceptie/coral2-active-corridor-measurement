"""Audit the complete four-arm experiment and estimate the 95 nine-cell families."""
import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError('This audit requires assertions. Run without -O or PYTHONOPTIMIZE.')

def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(8, 50), default=8,
                        help='Expected matrix workers (8 for the rerun, 50 for standalone matrix.py).')
    ref = parser.add_mutually_exclusive_group()
    ref.add_argument('--fleet', type=Path,
                     help='Full fleet aggregate (default: ../fleet_async/meas_m2_fleet_async.json).')
    ref.add_argument('--interim-radio', type=Path, metavar='JSON',
                     help='Interim only: JSON list of 300 independent raw nominal radio_episode rows.')
    parser.add_argument('--check-only', action='store_true', help='Run every check and estimator without writing.')
    return parser.parse_args()

if __name__ == '__main__':
    args = arguments()

from matrix import ROOT,BASE,FLEET_DIR,SEEDS,ARMS,CONDITIONS,BSC,sha,manifest
from fleet_core.calibrate import slot_key, MIX
from radio_audit import METHODS, POINTS
from inference import signed_rank,holm

FILES=[ROOT/'rows'/f'{ep}.json' for ep in SEEDS]
FLEETS=['/'.join(sc) for sc in BSC]
NOMINAL={'Naive-Async':'baseline', 'Balanced':'lease_only'}
FLEET_NAMES={'completed_items':'retrieved', 'arrived_bays':'arrived',
             'direct_max_robots':'direct_revision_max_robots',
             'stale_linked_events':'stale_linked_collisions_instabilities'}
COUNTS=['completed_items','arrived_bays','v_false','v_count','physical_starts','stale_executions','stale_linked_events',
        'all_collisions_instabilities','revisions_per_episode','net_updates','direct_robot_updates','cascaded_robot_updates',
        'sent','dropped','wasted_bits','dispatched_bits']
RATIOS={'retrieval_pct':('completed_items','arrived_bays',1),'v_false_pct':('v_false','v_count',1),
        'stale_start_pct':('stale_executions','physical_starts',1),'awar_pct':('wasted_bits','dispatched_bits',1),
        'direct_revision_radius_pct':('direct_robot_updates','net_updates',9),'cascaded_revision_radius_pct':('cascaded_robot_updates','net_updates',9)}
METRICS=['throughput',*COUNTS[:10],*RATIOS,'direct_max_robots','cascaded_revision_max_pct']
C={'unified_minus_baseline':[-1,0,0,1],'perc_only_minus_baseline':[-1,0,1,0],
   'unified_minus_perc_only':[0,0,-1,1],'lease_only_minus_baseline':[-1,1,0,0],'interaction':[1,-1,-1,1]}
RNG=20261203
idx=np.random.default_rng(RNG).integers(50,size=(10000,50))
weights=np.array([np.bincount(i,minlength=50) for i in idx],float)
def ci(a):
    return np.quantile(a,[.025,.975]).tolist()
def stat(a):
    return dict(mean=float(a.mean()),ci95=ci((weights@a)/50))
def pooled(rows):
    ret={}
    for metric,(num,den,mul) in RATIOS.items():
        x,y=(np.array([r[k] for r in rows]) for k in (num,den))
        assert min(y)>0
        ret[metric]=(100*x.sum()/(mul*y.sum()),100*(weights@x)/(mul*(weights@y)))
    return ret

def unique_object(pairs):
    obj = dict(pairs)
    assert len(obj) == len(pairs), 'Duplicate JSON key'
    return obj


def reject_nonfinite(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def decode(data):
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=reject_nonfinite)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def runtime_design(workers):
    data = (ROOT/'runtime_design.json').read_bytes()
    design = decode(data)
    current = json.loads(json.dumps(manifest()))
    # The launcher sets the pool size before manifest(). Analysis modules are
    # loaded only here and hashed separately, never excluded from the run itself.
    assert current['workers'] == 50 and workers in (8, 50)
    current['workers'] = workers
    for f in ('fleet_async/inference.py', 'compound_stress/aggregate.py'):
        del current['sources'][f]
    assert design['sources'] == current['sources'], sorted(
        k for k in design['sources'].keys() | current['sources'].keys()
        if design['sources'].get(k) != current['sources'].get(k))
    assert design == current, [k for k in current.keys() | design.keys() if design.get(k) != current.get(k)]
    design['runtime_design_sha256'] = digest(data)
    assert SEEDS == range(8000000, 8000050)
    assert list(ARMS) == ['baseline', 'lease_only', 'perc_only', 'unified']
    assert {method: arm for arm, (engine, method) in ARMS.items() if engine == 'v1'} == NOMINAL
    assert list(CONDITIONS) == ['nominal_sync', 'flip5_async', 'patch5_async']
    return design


def check_scenes(ep, rows, hashes):
    # Each slot is activated at generation zero and then at consecutive
    # generations. Different arms can activate different numbers of successors.
    arrivals = [r['arrived_bays'] for r in rows]
    assert max(arrivals) <= len(hashes) <= 18 + sum(n-18 for n in arrivals), ep
    remaining = set(hashes)
    for slot in range(18):
        generation = 0
        while True:
            reg, seed, clutter, _ = slot_key('test', ep, slot, generation, MIX['Balanced'])
            key = f'{seed%97:02d}/{reg}-{seed}-{clutter}.json'
            if key not in remaining:
                break
            remaining.remove(key)
            paths = [base/'scenes'/key for base in (FLEET_DIR, ROOT)]
            assert any(p.is_file() for p in paths), key
            assert all(sha(p) == hashes[key] for p in paths if p.is_file()), key
            generation += 1
        assert generation > 0, (ep, slot)
    assert not remaining, (ep, remaining)


def audit_row(r):
    key = r['sc'], r['sensor'], r['arm'], r['ep']
    numeric = set(METRICS) | set(COUNTS) | {'makespan'}
    assert set(r) == numeric | {'sc','sensor','arm','ep','reach_histogram'}, key
    assert all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in numeric), key
    assert all(type(r[k]) is int and r[k] >= 0 for k in [*COUNTS, 'direct_max_robots']), key
    if r['sc'].endswith('/batch'):
        assert r['arrived_bays'] == 18 and 0 < r['makespan'] <= 90, key
        assert r['makespan'] == 90 or r['completed_items'] == 18, key
    else:
        assert r['arrived_bays'] >= 18 and r['makespan'] == 120, key
    assert r['completed_items'] <= r['arrived_bays'], key
    assert r['v_false'] <= r['v_count'] <= r['arrived_bays'], key
    assert r['dropped'] <= r['sent'] and (r['sensor'] != 'nominal_sync' or r['dropped'] == 0), key
    assert r['stale_linked_events'] <= r['stale_executions'] <= r['physical_starts'], key
    assert r['stale_linked_events'] <= r['all_collisions_instabilities'], key
    if ARMS[r['arm']][1] == 'Balanced':
        assert r['stale_executions'] == 0, key
    assert r['throughput'] == 60*r['completed_items']/r['makespan'], key
    for metric, (num, den, scale) in RATIOS.items():
        assert r[den] > 0, (key, den)
        # Preserve the runtime's order of floating-point operations.
        value = (100*(r[num]/r[den]) if metric in ('retrieval_pct','awar_pct')
                 else 100*r[num]/(scale*r[den]))
        assert r[metric] == value, (key, metric, r[metric], value)
    hist = r['reach_histogram']
    assert hist and all(type(x) is int for triple in hist for x in triple), key
    assert [(d,c) for d,c,w in hist] == sorted({(d,c) for d,c,w in hist}), key
    assert all(0 <= d <= 3 and d <= c <= 9 and w > 0 for d,c,w in hist), key
    assert sum(w for d,c,w in hist) == r['net_updates'], key
    assert sum(d*w for d,c,w in hist) == r['direct_robot_updates'], key
    assert sum(c*w for d,c,w in hist) == r['cascaded_robot_updates'], key
    assert max(d for d,c,w in hist) == r['direct_max_robots'], key
    assert 100*max(c for d,c,w in hist)/9 == r['cascaded_revision_max_pct'], key
    return key


def read_rows(design):
    assert set(FILES) == set((ROOT/'rows').glob('*.json'))
    rows, scenes, hashes = {}, {}, {}
    for ep, f in zip(SEEDS, FILES):
        data = f.read_bytes()
        hashes[f.name] = digest(data)
        shard = decode(data)
        assert set(shard) == {'episodes','scene_hashes'} and len(shard['episodes']) == 36, f
        for r in shard['episodes']:
            assert type(r['ep']) is int and r['ep'] == ep, f
            key = audit_row(r)
            assert key not in rows, key
            rows[key] = r
        check_scenes(ep, shard['episodes'], shard['scene_hashes'])
        for k, v in shard['scene_hashes'].items():
            assert scenes.setdefault(k,v) == v, k
    expected = set(itertools.product(FLEETS, CONDITIONS, ARMS, SEEDS))
    assert len(rows) == len(expected) == 1800 and rows.keys() == expected
    design['scenes'] = dict(count=len(scenes), sha256=digest(json.dumps(scenes,sort_keys=True).encode()))
    design['row_sha256'] = hashes
    return rows


def fleet_rows(fleet, design):
    """Bind the complete fleet table to its own 700 shards, including the 150 radio shards."""
    assert isinstance(fleet, dict) and 'verification' in fleet, 'A complete fleet aggregate is required'
    verification = fleet['verification']
    expected = dict(main=10000, blind=2200, stop=800, large=400, radio=3750, scale=2750, uncapped=150)
    assert verification['rollouts_by_suite'] == expected and verification['attempts'] == sum(expected.values())
    assert verification['missing_cells'] == verification['nonfinite_values'] == 0
    assert fleet['design']['heldout'] == [SEEDS.start, SEEDS.stop-1]
    assert set(fleet['raw']) == set(expected) - {'uncapped'}
    assert len(fleet['scale_36_unbounded_hybmatch']['records']) == expected['uncapped']
    policy_cells = weight_cells = 0
    for section, cells in fleet['raw'].items():
        scenarios = fleet['design']['scenarios'][section]
        assert set(cells) == set(scenarios), section
        count = 0
        for cell, methods in cells.items():
            assert set(methods) == set(scenarios[cell]), (section, cell)
            for table in methods.values():
                n = len(table['retrieved'])
                assert n and all(len(a) == n and all(len(v) == 50 and np.isfinite(v).all()
                                                     for v in a) for a in table.values())
                policy_cells += 1
                weight_cells += n
                count += n * 50
        assert count == expected[section], section
    assert policy_cells == verification['policy_cells'] == 232
    assert weight_cells == verification['weight_cells'] == 398
    # Compare the shared simulator, radio code, native solver and parameters.
    # The complete matrix source set was checked against runtime_design above.
    assert 'source_sha256' in fleet['environment'], 'Expected the new fleet aggregate with source hashes'
    sources = fleet['environment']['source_sha256']
    shared = {name for name in design['sources'] if name.startswith(('simulator/', 'fleet_async/fleet_core/'))}
    shared.update('fleet_async/'+name for name in ('async_lease_runner.py', 'radio_audit.py', 'sync.py',
                  'hybmatch_dispatch.py', 'clocked_dispatch.py', 'locked.json', 'calibration.json', 'posterior.json'))
    for name in sorted(shared):
        assert sources['code/'+name] == design['sources'][name], name

    groups = ['main','asym','blind','large','stop','strict','radio0','radio1','radio2',
              'scale0','scale1','scale2','scale3','scale4']
    files = {FLEET_DIR/'shards'/f'{g}_{ep}.json' for g in groups
             for ep in (range(9000000,9000050) if g == 'blind' else SEEDS)}
    assert len(files) == 700 and files == set((FLEET_DIR/'shards').glob('*.json'))
    checksum = hashlib.sha256()
    nominal = []
    for path in sorted(files):
        data = path.read_bytes()
        checksum.update(f'{path.relative_to(FLEET_DIR)} {digest(data)}\n'.encode())
        if not path.name.startswith('radio'):
            continue
        group, ep = path.stem.split('_')
        sc = FLEETS[int(group[-1])]
        radio = decode(data)
        points = {(r['method'], (r['delay'], r['drop'])) for r in radio}
        assert len(radio) == len(points) == 25 and points == set(itertools.product(METHODS, POINTS)), path
        for r in radio:
            assert (r['ep'],r['sc'],r['train_seed'],r['n'],r['m']) == (int(ep),sc,0,9,18), path
            if r['delay'] == r['drop'] == 0 and r['method'] in NOMINAL:
                nominal.append(r)
    assert fleet['source_manifests']['shards/*.json'] == dict(count=len(files), sha256=checksum.hexdigest())
    return nominal


def check_nominal(rows, design, args):
    interim = args.interim_radio is not None
    path = args.interim_radio if interim else (args.fleet or FLEET_DIR/'meas_m2_fleet_async.json')
    data = path.read_bytes()
    reference = decode(data)
    records = reference if interim else fleet_rows(reference, design)
    assert isinstance(records, list) and len(records) == 300
    checked = set()
    for r in records:
        assert type(r['ep']) is int and r['ep'] in SEEDS and r['sc'] in FLEETS
        assert (r['n'],r['m'],r['delay'],r['drop'],r['train_seed']) == (9,18,0,0,0)
        key = r['sc'], 'nominal_sync', NOMINAL[r['method']], r['ep']
        assert key not in checked, key
        checked.add(key)
        assert r['stale_collision'] == r['stale_linked_collisions_instabilities'], key
        assert r['all_collision'] == r['all_collisions_instabilities'], key
        mapped = dict(arm=key[2], sensor=key[1],
                      v_false_pct=100*r['v_false']/r['v_count'],
                      stale_start_pct=100*r['stale_executions']/r['physical_starts'])
        for k, value in rows[key].items():
            got = mapped[k] if k in mapped else r[FLEET_NAMES.get(k,k)]
            assert got == value, (key, k, got, value)
        if not interim:
            # M2 stores a subset of the radio fields. Check all original M3
            # comparisons again against its [weight][ascending seed] arrays.
            table = reference['raw']['radio'][r['sc']+'@0s/0%'][r['method']]
            i = r['ep'] - SEEDS.start
            for k in [*METRICS, 'makespan', 'sent', 'dropped', 'direct_robot_updates', 'cascaded_robot_updates']:
                if k in ('v_false','v_count','v_false_pct'):
                    continue
                name = FLEET_NAMES.get(k,k)
                if k == 'stale_start_pct':
                    got = 100*table['stale_executions'][0][i]/table['physical_starts'][0][i]
                else:
                    assert len(table[name]) == 1, (key, name)
                    got = table[name][0][i]
                assert rows[key][k] == got, (key, k, rows[key][k], got)
    assert checked == set(itertools.product(FLEETS, ['nominal_sync'], NOMINAL.values(), SEEDS))
    design['nominal_reference'] = dict(kind='interim_radio' if interim else 'full_fleet', sha256=digest(data))
    if not interim:
        design['nominal_reference']['shards'] = reference['source_manifests']['shards/*.json']
    return len(checked)


def assemble(args):
    design = runtime_design(args.workers)
    key = read_rows(design)
    raw = list(key.values())
    checked = check_nominal(key, design, args)
    families=defaultdict(list)
    cells={}
    for sc in design['fleets']:
        cells[sc]={}
        for condition in CONDITIONS:
            cell=cells[sc][condition]=dict(arms={},contrasts={},pooled_contrasts={})
            arrays=[];prs=[]
            for arm in ARMS:
                rows=[key[sc,condition,arm,ep] for ep in SEEDS]
                totals={k:int(sum(r[k] for r in rows)) for k in COUNTS}
                p=pooled(rows)
                prs.append(p)
                arr=np.array([[r[k] for k in METRICS] for r in rows],float)
                arrays.append(arr)
                cell['arms'][arm]=dict(episodes=len(rows),totals=totals,
                    direct_max_robots=max(r['direct_max_robots'] for r in rows),
                    cascaded_revision_max_pct=max(r['cascaded_revision_max_pct'] for r in rows),
                    pooled={k:dict(pct=float(a),ci95=ci(v)) for k,(a,v) in p.items()},
                    metrics={k:stat(arr[:,j]) for j,k in enumerate(METRICS)})
            for name,coef in C.items():
                delta=np.einsum('i,ijk->jk',coef,arrays)
                d=cell['contrasts'][name]={}
                for j,k in enumerate(METRICS):
                    x=delta[:,j]
                    d[k]=dict(**stat(x),**signed_rank(x))
                    families[name,k].append(d[k])
                cell['pooled_contrasts'][name]={k:dict(delta_pp=float(sum(c*p[k][0] for c,p in zip(coef,prs))),
                    ci95=ci(sum(c*p[k][1] for c,p in zip(coef,prs)))) for k in RATIOS}
    assert len(families) == 95 and set(families) == set(itertools.product(C, METRICS))
    assert sum(map(len, families.values())) == 855
    for rows in families.values():
        assert len(rows)==9
        holm(rows)
        assert all(r['family_n'] == 9 and 0 <= r['p_exact'] <= r['p_holm'] <= 1 for r in rows)
    design['analysis_sha256']={str(f.relative_to(BASE)):sha(f) for f in (ROOT/'aggregate.py',FLEET_DIR/'inference.py')}
    payload=dict(schema='CORAL2-CompoundStress-v1',design=design,arm_order=list(ARMS),contrast_coefficients=C,paired_metric_order=METRICS,
        inference=dict(bootstrap_replicates=len(idx),seed=RNG,interval='Pointwise 95% percentile, paired resampling of common test seed IDs across all arms.',
                       test='Exact two-sided signed-rank sign permutations after rounding to 12 decimals, omitting zeros, midranks for ties. Pooled ratios have paired bootstrap CIs only.',
                       family='Holm across nine fleet x condition cells separately per episode metric and contrast.',
                       units='Episode means, counts per episode, throughput in items/min, percentages and differences in pp. Maxima in metrics are means of episode maxima. Arm maxima are over individual updates.',
                       definitions='Retrieval uses actual arrivals. Pooled ratios weight by total exposures. Direct counts eligible live retargets to the source bay inside the frontier (comparable subset for Naive). Cascaded includes all attributed downstream revisions. V false = ever closed before first clear. Physical starts = clears and grasps. AWAR uses wasted / dispatched bits.'),
        audit=dict(rollouts=len(raw),cells=9,arm_cells=36,missing_cells=0,missing_episodes=0,
                   nonfinite_values=0,tests=len(families)*9,holm_families=len(families)),
        cells=cells,episodes=raw)
    if args.interim_radio is None:
        payload['audit']['nominal_v1_matches_m2'] = checked
    else:
        payload['schema'] += '-interim'
        payload['audit']['nominal_v1_matches_interim_radio'] = checked
    return payload


def main(args):
    payload = assemble(args)
    text = json.dumps(payload,indent=1,allow_nan=False,ensure_ascii=False)+'\n'
    if not args.check_only:
        suffix = '.interim.json' if args.interim_radio is not None else '.json'
        path = ROOT/('meas_m3_compound_stress'+suffix)
        tmp = path.with_suffix('.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(path)
        print(path, sha(path))
    print(payload['audit'])
    for sc,ss in payload['cells'].items():
        for sen,d in ss.items():
            print(sc,sen,*[(k,round(x['retrieval_pct']['mean'],3),round(x['retrieval_pct']['p_holm'],6)) for k,x in d['contrasts'].items()])
if __name__=='__main__':main(args)
