"""Reconstruct the observation and time budgets behind the post hoc contrasts.

Default: check the public projection and its full archived index. --source accepts a
run's code/perception_clearing/rows directory or the original single-bay tar.gz.
--replay makes fresh decisions in the 178 Full episodes highlighted in the text.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
TRANSIENT = ('pixel_flip_5pct', 'pixel_flip_10pct', 'structured_patch_e3', 'structured_patch_5x5')
PERSISTENT = 'view_persistent_3d_mislab'
FIELDS = 'seed sensor regime method status views first_closed clears first_clear_view clear_reasons contacts elapsed_s scene_sha256 frame0_sha256'.split()


def projection(row):
    r = {k: row[k] for k in FIELDS}
    r['clear_reasons'] = '|'.join(r['clear_reasons'])
    r['contacts'] = ''.join(str(int(x)) for x in r['contacts'])
    assert len(r['contacts']) == r['clears'] == len(row['clear_reasons'])
    return {k: '' if v is None else str(v) for k, v in r.items()}


def wanted(sensor, group, method):
    if sensor == PERSISTENT:
        return group == 'V' and method == 'full'
    return (sensor in TRANSIENT and group in ('V', 'B') and
            (method == 'full' or (method == 'full_no_lr' and group == 'B')))


def sources(path):
    if path.is_dir():
        for p in sorted(path.glob('held_*_[VB].json')):
            yield from json.loads(p.read_bytes())
    else:
        with tarfile.open(path, 'r|gz') as arc:
            for p in arc:
                if re.fullmatch(r'(?:\./)?code/perception_clearing/rows/held_\d+_[VB]\.json', p.name):
                    assert p.isfile()
                    yield from json.load(arc.extractfile(p))


def collect(path):
    entries = [projection(r) for r in sources(path)
               if r['stage'] == 'held' and r['protocol'] == 'B'
               and wanted(r['sensor'], r['regime'], r['method'])]
    assert len(entries) == 1300
    stream = io.StringIO()
    w = csv.DictWriter(stream, FIELDS, lineterminator='\n')
    w.writeheader()
    w.writerows(sorted(entries, key=lambda r: tuple(r[k] for k in FIELDS[:4])))
    return stream.getvalue().encode()


def verify(folder):
    index = json.loads((folder.parent/'data/single_bay_metrology.json').read_bytes())['episode_index']
    expected = {}
    for key, block in index['rows_by_stage_sensor_method_protocol'].items():
        stage, sensor, method, protocol = key.split('/')
        if stage != 'held' or protocol != 'B':
            continue
        for values in block:
            row = dict(zip(index['columns'], values, strict=True))
            if wanted(sensor, row['regime'], method):
                h = (sensor, row['regime'], method, row['seed'])
                assert h not in expected
                expected[h] = row
    with (folder/'action_budget.csv').open() as stream:
        table = {}
        for r in csv.DictReader(stream):
            h = r['sensor'], r['regime'], r['method'], int(r['seed'])
            target = expected.pop(h)
            for k in ('status', 'views', 'first_closed', 'clears'):
                assert r[k] == ('' if target[k] is None else str(target[k])), (h, k)
            assert len(r['contacts']) == int(r['clears'])
            table[h] = r
    assert not expected and len(table) == 1300
    print('[PASS] 1,300 indexed action histories')
    chosen = []
    only = set()
    for sensor, n, wins, n_v in zip(TRANSIENT, (8,8,8,12), (4,4,5,5), (14,14,8,6)):
        cases, retrieved, v_pushes = [], 0, []
        for seed in range(1900000, 1900100):
            full, no_lr = [table[sensor, 'B', model, seed] for model in ('full','full_no_lr')]
            assert all(full[k] == no_lr[k] for k in ('scene_sha256','frame0_sha256'))
            if not full['first_closed'] and no_lr['first_closed']:
                cases.append(full)
                only.add(seed)
                retrieved += no_lr['status'] == 'retrieved'
                assert full['status'] == 'aborted' and full['views'] == '13'
                assert full['first_clear_view'] == '12' and full['contacts'] == '1'
                assert full['clear_reasons'] == 'search_budget'
                assert math.isclose(float(full['elapsed_s']), 12*1.6 + 4, rel_tol=0, abs_tol=1e-12)
            v = table[sensor, 'V', 'full', seed]
            if int(v['clears']):
                assert not v['first_closed'] and v['clear_reasons'].split('|')[0] == 'search_budget'
                assert v['status'] != 'retrieved'
                v_pushes.append(v)
        assert (len(cases), retrieved, len(v_pushes)) == (n, wins, n_v)
        chosen.extend(cases + v_pushes)
    assert len(only) == 17 and len(chosen) == 78
    print('[PASS] 36 No-LR-only B declarations on 17 seeds, Full pushed after view 12 and used 23.2 s')
    print('[PASS] 42 transient V episodes with budget pushes')
    for seed in range(1900000, 1900100):
        r = table[PERSISTENT, 'V', 'full', seed]
        assert (r['status'], r['views'], r['clears'], r['first_closed']) == ('aborted','2','0','')
        assert math.isclose(float(r['elapsed_s']), 1.6 + 9*3, rel_tol=0, abs_tol=1e-12)
        chosen.append(r)
    print('[PASS] Inferred from elapsed simulation time: 100 persistent V episodes at 2 views and 9 unsuccessful attempts each')
    return chosen


def replay(records):
    sys.path.insert(0, str(HERE.parent/'code/perception_clearing'))
    import evaluate as ev
    for i, ref in enumerate(records, 1):
        seed, sensor, group = int(ref['seed']), ref['sensor'], ref['regime']
        scene, sku, reg = ev.load_scene('held', seed, group)
        row, trace = ev.episode('held', scene, sku, reg, seed, sensor, 'full', 'B', {}, True)
        got = projection(row)
        assert got == ref, (seed, sensor, group, {k: (ref[k],got[k]) for k in FIELDS if ref[k]!=got[k]})
        steps = trace['steps']
        acts = [s['action']['action'] for s in steps]
        if sensor == PERSISTENT:
            assert acts == ['observe'] + ['grasp']*9 + ['abort'], (seed,acts)
            assert len({s['action']['corridor'] for s in steps[1:-1]}) == 9
        elif group == 'B':
            assert acts == ['observe']*11 + ['clear','observe','abort'], (seed,acts)
            assert steps[-2]['reason'] == 'verify_after_clear'
        else:
            j = acts.index('clear')
            assert steps[j+1]['reason'] == 'verify_after_clear'
        if i in (1, 78, len(records)):
            print('[PASS] Online decisions and action summaries', i, '/', len(records), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Python assertions must be enabled')
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--input', type=Path, default=HERE, help='supplementary directory alongside data')
    arg.add_argument('--source', type=Path, help='raw rows directory or single-bay archive')
    arg.add_argument('--output', type=Path, help='write a new CSV from --source instead of checking')
    arg.add_argument('--replay', action='store_true', help='run selected episodes in the simulator')
    args = arg.parse_args()
    if args.output:
        if not args.source or args.replay:
            arg.error('--output requires --source without --replay')
        content = collect(args.source)
        with args.output.open('xb') as dest:
            dest.write(content)
    else:
        if args.source:
            assert (args.input/'action_budget.csv').read_bytes() == collect(args.source)
            print('[PASS] Raw projection identical')
        selected = verify(args.input)
        if args.replay:
            replay(selected)
