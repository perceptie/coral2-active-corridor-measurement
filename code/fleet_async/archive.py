"""Provenance of historical references. No historical row enters a fresh estimate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FLEET = ROOT.parents[1] / 'data/fleet_async_scaling.json'
# SHA-256 of the canonical mip_oracle object in the 15e3d50 public artifact.
MIP_SHA = '3465199583f834649ab4b1d85e16beea1b10552460348227bb279a3b598268c9'
HISTORY = {
    'historical_rule.json': '86ddbcfe18278e940237a167752e9b94c04f8a2d5faf82640aa56a29fe816120',
    'parity.json': '8dd61adc558c3792ea9eafa5eae0c44a4fb6b2efedf4ddcfdddab221db91f7f1',
}
SOLVER_INPUTS = {
    'layer2_main_results.json': 'a29cd79dac85db844c788740d1f390c8ea2d34bb88e4eb7b873b8dac67b8f14c',
    'layer2_scalability_generalization.json': 'f2a1734a43af8f8128380ec0bfd60d65a09f984f192a35b0de2a5d5b7e1b5686',
}


def pinned(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f'Historical input checksum mismatch for {path.name}')
    return json.loads(content)


def validate_oracle(summary):
    packed = json.dumps(summary, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if hashlib.sha256(packed.encode()).hexdigest() != MIP_SHA:
        raise ValueError('MIP reference differs from the archived Phase-1 summary')
    return summary


def reference():
    """Only the already published, independently pinned MIP table is imported."""
    return validate_oracle(json.loads(FLEET.read_bytes())['mip_oracle'])


def historical_comparison():
    replay = pinned(ROOT/'parity.json', HISTORY['parity.json'])
    assert len(replay['phase1_cpu']) == 6 and len(replay['radio']) == 5
    assert all(not rec['disagreements'] for k in ('phase1_cpu', 'radio') for rec in replay[k])
    return dict(role='Historical controls only. No new MIP solve or historical policy replay. '
                     'Neither the solver windows nor the old parity probes enter current estimates.',
                mip_source='15e3d50 data/fleet_async_scaling.json#mip_oracle',
                mip_sha256=MIP_SHA, original_cpu_replay=replay)


def threshold_comparison(records):
    """Compare actual (weight, episode) sets without treating equality as a requirement."""
    old = pinned(ROOT/'historical_rule.json', HISTORY['historical_rule.json'])
    original = {(202, ep) for ep in old['archived_censored']}
    over = {(202, int(ep)) for ep in old['archived_complete_above_limit']}
    assert not original & over and all(n > 20000 for n in old['archived_complete_above_limit'].values())
    historical = original | over
    current = {(r['train_seed'], r['ep']) for r in records if r['censored']}
    return dict(**old, archived_train_seed=202, key_order=['train_seed', 'ep'],
                same_episode_set_at_uniform_cutoff=current == historical,
                only_historical=[list(k) for k in sorted(historical-current)],
                only_current=[list(k) for k in sorted(current-historical)],
                role='Historical stopping rule only. The old archived censored and above-limit '
                     'episodes form a reference set at 20,000 calls. Different controller versions '
                     'can also change this set. No historical outcomes are used for current estimates.')


def load_archive(directory):
    """Optional audit for custodians of the original solver logs."""
    first, second = [pinned(directory/name, digest) for name, digest in SOLVER_INPUTS.items()]
    return first['rollouts'], second['scalability']['rollouts']


def oracle(main,scale):
    unique={}; total=0
    for r in main+scale:
        if r['method']!='MIP-Oracle':continue
        total+=1
        key=r['scenario'],r['episode_seed']
        if key in unique:assert r==unique[key]
        unique[key]=r
    def summarize(rows):
        status=Counter(w['status'] for r in rows for w in r['oracle_solutions'])
        native=sum(r['cbc_native_exits'] for r in rows)
        assert native==sum(len(w['cbc_native_faults']) for r in rows for w in r['oracle_solutions'])
        return dict(episodes=len(rows),windows=sum(status.values()),proven_optimal_windows=status['optimal'],status_counts=dict(status),cbc_error_episodes=sum(r['cbc_native_exits']>0 for r in rows),cbc_error_windows=status['cbc_error_verified_feasible_incumbent'],cbc_native_exits=native,cbc_retries=sum(r['cbc_retries'] for r in rows),cbc_finished_retries=sum(r['cbc_finished_retries'] for r in rows),wall_budget_reached_episodes=sum(r['mip_episode_wall_budget_reached'] for r in rows),means={k:float(np.mean([r[k] for r in rows])) for k in ['retrieved','arrived','awar','retrieval_rate','throughput','makespan','mip_wall_seconds']})
    def group(rows):
        out={}
        for sc in sorted(set(r['scenario'] for r in rows)):
            rec=sorted([r for r in rows if r['scenario']==sc],key=lambda r:r['episode_seed'])
            assert [r['episode_seed'] for r in rec]==list(range(8000000,8000050))
            out[sc]=dict(**summarize(rec),episodes_with_cbc_errors=[r['episode_seed'] for r in rec if r['cbc_native_exits']])
        return out
    summary=summarize(list(unique.values()))
    assert summary['episodes']==600 and total==650 and summary['windows']==780
    return dict(source='Archived Phase-1 MIP-Oracle only. Privileged 15 s/window CBC model with physical replay. Retain failures and incumbents. Deduplicate by (scenario, episode_seed) after equality check. No fresh solver or hardware estimates.',input_rows=total,duplicates=total-len(unique),pooled=summary,main=summarize([r for r in main if r['method']=='MIP-Oracle']),scalability=summarize([r for r in scale if r['method']=='MIP-Oracle']),by_scenario=group(list(unique.values())))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver-dir', type=Path, help='Optional directory of original Phase-1 solver logs')
    args = parser.parse_args()
    ref = reference()
    if args.solver_dir:
        assert validate_oracle(oracle(*load_archive(args.solver_dir))) == ref
        print('Historical solver logs reproduce the deduplicated MIP table')
    print(historical_comparison()['role'], ref['pooled'])
