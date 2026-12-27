"""Selected BASE_SCHED and the paired price sweep on unpriced local prefixes."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parent
DEV = range(460110, 460116)
BAYS = range(18)
MAX_PREFIXES = 6
# Generate both recorded clipping prices from the same positive endpoint.
CLIP_HIGH = float(Decimal(2).exp())
TOLS = {'0': 0., '1e-6': 1e-6, '1e-4': 1e-4}
BASE_SCHED=dict(warp=1.,min_p=.56,risk=5.,hedge=.57,preserve=.42)


def stop_episode(sc,ep,method):
    import sync
    from fleet_core.core import row
    from e2.fleet import FleetEnv, schedule
    env=FleetEnv(*sc,method,'test',BASE_SCHED)
    env.reset(seed=ep)
    times=[]
    while True:
        t=perf_counter_ns()
        cmd=schedule(env)
        times.append((perf_counter_ns()-t)*1e-6)
        _,_,done,trunc,_=env.step(cmd)
        if done or trunc:break
    env.compute_seconds=sum(times)*.001
    return sync.timed(dict(row(env,sc,ep,method),**env.extras(),n=9,m=18,train_seed=0),times)


def select(score,rtol):
    top=score.max()
    return int(np.flatnonzero(score>=top-rtol*max(1.,abs(top)))[0])


def score_pairs(local, spectra):
    # Keep the original float32 arithmetic, including the reciprocal ordering.
    results = {}
    for tag, logw in [('registered', np.log(4.)), ('clip_endpoints', 2.)]:
        w = np.exp(np.clip(logw, -2., 2.))
        low, high = np.float32(1/w), np.float32(w)
        for f in (.2, 0.):
            # Round each product before adding. A fused BLAS dot can break ties differently.
            a = np.multiply(spectra[:, 0], low, dtype=np.float32)
            a += np.multiply(spectra[:, 1], high, dtype=np.float32)
            b = np.multiply(spectra[:, 0], high, dtype=np.float32)
            b += np.multiply(spectra[:, 1], low, dtype=np.float32)
            if f:
                a = a + f*local
                b = b + f*local
            h, l = select(a, 0), select(b, 0)
            gap = max(float((a[h]-a[l])/max(1., abs(a[h]))),
                      float((b[l]-b[h])/max(1., abs(b[l]))))
            results[f'{tag}_F{f}'] = dict(relative_gap=gap,
                chosen=[[select(a, t), select(b, t)] for t in TOLS.values()])
    return results


def summarize(rows):
    summary = {}
    for key in ('registered_F0.2', 'registered_F0.0', 'clip_endpoints_F0.2', 'clip_endpoints_F0.0'):
        group = [r['scores'][key] for r in rows]
        switches = {tol: sum(x['chosen'][j][0] != x['chosen'][j][1] for x in group)
                    for j, tol in enumerate(TOLS)}
        summary[key] = dict(n=len(rows), raw_switches=switches['0'],
                            switches_by_rtol=switches,
                            max_relative_score_gap=max(x['relative_gap'] for x in group))
    return summary


def validate_price(data):
    """Audit every slot, prefix, local successor and reciprocal price choice."""
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    assert data['dev2'] == [DEV.start, DEV.stop-1] and data['rtol'] == list(TOLS.values())
    assert data['log_weight_clip'] == [-2., 2.]
    assert data['registered'] == [[.25, 4.], [4., .25]]
    # libm can differ in the final binary64 bit. The applied weights are float32.
    endpoints = np.asarray(data['clip_endpoints'])
    assert endpoints.shape == (2, 2)
    assert np.array_equal(endpoints.astype(np.float32),
                          np.exp([[-2., 2.], [2., -2.]]).astype(np.float32))
    paths = {}
    for slot in data['bays']:
        key = slot['episode'], slot['bay']
        path = slot['path']
        assert key not in paths and all(type(k) is int for k in key)
        assert 1 <= len(path) <= MAX_PREFIXES
        assert all(type(v) is int and 0 <= v < 13 for v in path)
        assert all(type(slot[k]) is bool for k in ('cert', 'closed', 'view_available'))
        assert len(path) == MAX_PREFIXES or slot['cert'] or slot['closed'] or not slot['view_available']
        paths[key] = path
    assert set(paths) == {(e, b) for e in DEV for b in BAYS}
    expected = {(e, b, tuple(path[:j])): path[j] for (e, b), path in paths.items()
                for j in range(len(path))}
    rows = data['beliefs']
    for r in rows:
        key = r['episode'], r['bay'], tuple(r['prefix'])
        assert all(type(k) is int for k in (*key[:2], *key[2])) and key in expected, key
        visited = {0, *r['prefix']}
        assert {j for j, v in enumerate(r['local']) if v == 'visited'} == visited
        local = np.array([-np.inf if v == 'visited' else v for v in r['local']], np.float32)
        spectra = np.asarray(r['spectra'], np.float32)
        assert local.shape == (13,) and spectra.shape == (13, 2)
        assert np.isfinite(local).sum() == 13-len(visited) and np.isfinite(spectra).all()
        assert int(local.argmax()) == expected.pop(key), key
        assert r['scores'] == score_pairs(local, spectra), key
    assert not expected, sorted(expected)[:3]
    counts = Counter(r['episode'] for r in rows)
    assert data['n_by_episode'] == {str(e): counts[e] for e in DEV}
    assert data['summary'] == summarize(rows)


def _price_components(b, e):
    """Same two physical channels, with a specified projection for the price test."""
    from coral.config import MISS
    from coral.corridor_belief import _visibility_graph, N

    local = b.view_gains()[:, 0].copy()
    spectra = np.zeros((13, 2), np.float32)
    ids = np.flatnonzero(e.amb)
    if len(ids) and b.center is not None:
        inside, shadows = _visibility_graph(b.cfg.height, b.cfg.width, b.cfg.hfov)
        visible = np.empty(13*N+1, bool)
        views = visible[:-1].reshape(13, N)
        np.logical_and(inside, b.unknown, out=views)
        visible[shadows[b.labels != MISS]] = False
        near = 1./(1.+e.unknown[ids])
        near /= near.mean()
        weights = np.zeros((N, 2), np.float32)
        for j, w in zip(ids, near):
            weights[b._rows[j], 0] += 1./len(ids)
            weights[b._rows[j], 1] += w/len(ids)
        p = (1./(1.+np.exp(-b.log_odds.astype(np.float64)))).astype(np.float32)
        weights[:, 0] *= p
        weights[:, 1] *= 1.-p
        spectra = np.einsum('ik,kj->ij', views, weights, dtype=np.float64,
                            optimize=False).astype(np.float32)
    return local, spectra


def reproduce():
    """Isolate this diagnostic's projection and cache from all fleet controllers."""
    from unittest.mock import patch
    from fleet_core import physical
    with patch.object(physical, 'components', _price_components), patch.object(physical, 'NODES', {}):
        return _collect()


def _collect():
    from fleet_core.physical import Slot, NODES
    from fleet_core.calibrate import slot_key
    from coral.config import SimConfig
    from marl.env_wrapper import MIX
    rows, bays = [], []
    for ep in DEV:
        for m in BAYS:
            s = Slot(SimConfig(), slot_key('dev2', ep, m, 0, MIX['Balanced']))
            while not s.node.cert and not s.node.closed and s.node.raw[0] and len(s.path) < MAX_PREFIXES:
                loc, sp = s.node.local, s.node.spectra
                rows.append(dict(episode=ep, bay=m, prefix=list(s.path),
                                 local=['visited' if np.isneginf(v) else float(v) for v in loc],
                                 spectra=sp.tolist(), scores=score_pairs(loc, sp)))
                s.primitive(0, 'cdg', 'attr')
            bays.append(dict(episode=ep, bay=m, path=list(s.path), cert=bool(s.node.cert),
                             closed=bool(s.node.closed), view_available=bool(s.node.raw[0])))
        NODES.clear()
    result = dict(dev2=[DEV.start, DEV.stop-1],
                  n_by_episode=dict(Counter(str(r['episode']) for r in rows)),
                  log_weight_clip=[-2., 2.], registered=[[.25, 4.], [4., .25]],
                  clip_endpoints=[[1/CLIP_HIGH, CLIP_HIGH], [CLIP_HIGH, 1/CLIP_HIGH]],
                  rtol=list(TOLS.values()), summary=summarize(rows), beliefs=rows, bays=bays,
                  definition='Float32, smallest view index within rtol times max(1, abs(best score)). '
                  'Evaluate the sigmoid and sum visible contributions in float64, casting each '
                  'result to float32. Round the two price products separately before adding. '
                  'Gap is the maximum reciprocal normalized regret between raw winners. '
                  'Each unpriced local path supplies at most six pre-action beliefs. '
                  'The visited token records a masked local gain of negative infinity. '
                  'Clipping endpoints and the zero local term are sensitivity checks.')
    validate_price(result)
    return result


def price(check=None):
    result = reproduce()
    if check is None:
        from fleet_core.core import write
        write(ROOT/'price.json', result)
    else:
        record = json.loads(Path(check).read_bytes())
        saved = record.get('camera_price', record)
        validate_price(saved)
        assert saved == result, 'Development replay differs from the supplied file'
    print(len(result['bays']), 'bays', len(result['beliefs']), 'beliefs', result['summary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', type=Path, help='Regenerate from scenes and compare the full price object')
    modes.add_argument('--audit', type=Path, help='Recompute the sweep from recorded local gains and spectra')
    args = parser.parse_args()
    if args.audit:
        record = json.loads(args.audit.read_bytes())
        saved = record.get('camera_price', record)
        validate_price(saved)
        print('Verified recorded operands for', len(saved['beliefs']), 'beliefs', saved['summary'])
    else:
        price(args.check)
