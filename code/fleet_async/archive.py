"""Read original CBC windows and check common baseline physical metrics without mixing timings."""
from collections import Counter,defaultdict
import numpy as np
import json
from pathlib import Path
BASE=Path(__file__).resolve().parent/'historical_inputs'
def load_archive():
    if not BASE.is_dir():
        raise FileNotFoundError("Full aggregation requires historical solver rollouts. See supplementary/RUNTIME.md")
    main=json.loads((BASE/'layer2_main_results.json').read_text())['rollouts']
    scale=json.loads((BASE/'layer2_scalability_generalization.json').read_text())['scalability']['rollouts']
    return main,scale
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
    return dict(source='Archived baseline MIP-Oracle only. Privileged 15 s/window CBC model with physical replay. Retain failures and incumbents. Deduplicate by (scenario, episode_seed) after equality check. No fresh solver or hardware estimates.',input_rows=total,duplicates=total-len(unique),pooled=summary,main=summarize([r for r in main if r['method']=='MIP-Oracle']),scalability=summarize([r for r in scale if r['method']=='MIP-Oracle']),by_scenario=group(list(unique.values())))
def parity(t,main,scale):
    out={};names={'Rule-Corridor+Greedy':'Rule','CORAL-MARL':'CORAL-v1','HeteroMRTA-RL':'HeteroMRTA-RL'}
    for sec,rows in [('main',main),('scale',scale)]:
        counts=Counter();bad=Counter();examples=[]
        for r in rows:
            if r['training_regime']!='Combined' or r['method'] not in names:continue
            name=names[r['method']]
            team,mix,size,mode,*_=r['scenario'].split('_')
            if sec=='scale' and name!='CORAL-v1':continue
            cell=size if sec=='scale' else '/'.join([team,mix,mode])
            data=t[sec][cell][name]
            w=(r['training_seed'] or 0)//101
            j=max(0,w-1);ep=r['episode_seed']-8000000
            counts[name]+=1
            for k in ['retrieved','arrived','makespan','throughput','awar','revisions_per_episode','decisions']:
                got=data[k][j,ep]
                if abs(got-r[k])>1e-9:
                    bad[(name,k)]+=1
                    if len(examples)<6:examples.append(dict(episode=r['episode_seed'],train_seed=w*101,scenario=cell,method=name,key=k,fresh=got,archive=r[k]))
        out[sec]=dict(compared_rows=dict(counts),mismatched_fields={f'{a}/{b}':v for (a,b),v in bad.items()},examples=examples)
    return out
if __name__=='__main__':
    print(oracle(*load_archive())['pooled'])
