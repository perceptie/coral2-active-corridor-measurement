"""Online experiment runner. Simulator ground truth is read only by the evaluator."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from unittest.mock import patch as replace_attribute
import multiprocessing as mp
import os
import time
import numpy as np
from design import *

def observe_record(env,b):
    depth,seg,pose=env.last_frame
    ev=b.evaluation()
    return dict(view=env.views,epoch=env.clears,camera=asdict(pose),
                depth_m=np.where(np.isfinite(depth),depth,0.).tolist(),
                raw=env.raw,corrupted=seg,filtered=clean_surfaces(depth,seg),
                anchor_xy_m=None if b.center is None else b.center.copy(),
                locked=locked(b),alarmed=b.alarmed,closed=ev.closed,
                certified=np.flatnonzero(ev.cert),blocked=np.flatnonzero(ev.blk),
                ambiguous=np.flatnonzero(ev.amb),guard_log=b.guard_log.copy(),
                valid=np.flatnonzero(ev.valid),views_visited=sorted(b.visited))

def episode(stage,scene,sku,reg,seed,sensor,method,protocol,cache,record=False):
    cfg=config(sensor)
    env=Env(cfg,mode='observe_or_abort' if protocol=='A' else 'observe_clear_grasp')
    env.cache=cache
    b,policy=build(method,cfg,sku,protocol)
    with replace_attribute.object(ex,'belief_for',lambda *args:b):
        obs=env.initialize(scene,seed,sensor,0,0)
    signature=sha(obs['depth'].tobytes()+obs['segmentation'].tobytes())
    anchor=closed=infeasible=lock_view=first_guard=first_guard_lock=guard_infeasible=None
    closed_infeasible=guard_closed=None
    first_guarded=False
    pre_views=[]
    trials=[]
    on_steps=[]
    clear_reasons=[]
    executed=[]
    latencies=[]
    first_clears=0
    last_seen=0
    while env.status=='active':
        fresh=env.views!=last_seen
        if fresh and not env.clears:
            pre_views.append(env.last_frame[-1].view)
            guarded=bool(getattr(b,'alarmed',False))
            if guarded and first_guard is None:first_guard=env.views
            if anchor is None and locked(b):
                anchor=b.center.copy()
                lock_view=env.views
                first_guarded=guarded
                if reg=='V':infeasible=not physics.feasible_corridors(scene,anchor).any()
            if first_guard_lock is None and guarded and locked(b):
                first_guard_lock=env.views
                if reg=='V':guard_infeasible=not physics.feasible_corridors(scene,b.center).any()
            if closed is None and b.evaluation().closed:
                closed=env.views
                guard_closed=guarded
                if reg=='V':
                    closed_infeasible=not physics.feasible_corridors(scene,b.center).any()
            if stage=='cal' and method=='full' and reg in ('V','B') and b.last_trial is not None:
                live,hit,strict=b.last_trial
                # V null = physically feasible at the guarded lock. B alternative
                # = valid sweeps with real physical obstruction, excluding capture-only failures.
                usable=(physics.feasible_corridors(scene,b.center) if reg=='V'
                        else b._kin & physics.collision_mask(scene,*b.center))
                active=live & usable
                trials.append([env.views,int(active.sum()),int((active&hit).sum()),strict])
        last_seen=env.views
        if record:
            state=dict(frame=observe_record(env,b) if fresh else None,
                       scene_before=asdict(env._scene),elapsed_before_s=env.elapsed,
                       anchor_xy_m=None if b.center is None else b.center.copy(),
                       pending_before=getattr(policy,'pending',None))
        t0=time.perf_counter_ns()
        action,why=policy.act(obs,b)
        latencies.append((time.perf_counter_ns()-t0)/1e6)
        if action['action']=='clear':
            clear_reasons.append(why)
            if not env.clears:first_clears=env.views
        if record:
            state.update(action=action,reason=why,pending_after=policy.pending)
        obs,_,_,_,info=env.step(action)
        if action['action']=='clear':
            executed.append(bool(info.get('contact')))
        if record:
            state.update(info=info,scene_after=asdict(env._scene),elapsed_after_s=env.elapsed,status=env.status)
            on_steps.append(state)
    err=None if anchor is None else (anchor-scene.target.center)*1000
    row=dict(stage=stage,seed=seed,sku=sku,regime=reg,sensor=sensor,method=method,protocol=protocol,
             scene_sha256=sha(json.dumps(asdict(scene),sort_keys=True).encode()),frame0_sha256=signature,
             status=env.status,success=int(env.status=='retrieved'),views=env.views,pre_views=pre_views,
             clears=env.clears,elapsed_s=env.elapsed,disturbance=env.disturbance,
             preclear_extra_views=len(pre_views)-1,first_closed=closed,first_clear_view=first_clears,
             clear_reasons=clear_reasons,contacts=executed,lock_view=lock_view,first_guard_view=first_guard,
             first_guard_lock=first_guard_lock,guard_infeasible=guard_infeasible,
             first_guarded=first_guarded,guard_closed=guard_closed,
             anchor_delta_mm=err,anchor_error_mm=None if err is None else float(1000*np.linalg.norm(anchor-scene.target.center)),
             anchor_infeasible=infeasible,closed_infeasible=closed_infeasible,
             trials=trials,planner_ms=getattr(b,'dag_ms',[]),dep_search_ms=getattr(b,'dep_ms',[]),
             policy_ms=latencies,chain_plans=getattr(policy,'chain_plans',0),
             second_steps=getattr(policy,'second_steps',0))
    if record:
        trace=dict(seed=seed,stage=stage,regime=reg,sku=sku,sensor=sensor,method=method,protocol=protocol,
                   initial=asdict(scene),steps=on_steps,final_status=env.status,views=env.views,
                   clears=env.clears,verified_second_strokes=row['second_steps'],frame0_sha256=signature)
        row['online_sha256']=sha(pack(trace))
        return row,trace
    return row,None

def do_job(job):
    stage,seed,reg=job
    path=OUT/'rows'/f'{stage}_{seed}_{reg or "suite"}.json'
    scene,sku,reg=load_scene(stage,seed,reg)
    data=[]
    cache={}
    with shape_physics() if stage in ('raw','chain') else nullcontext():
        for sensor,method,protocol in cells(stage):
            record=method=='full' and (stage=='chain' or
                      (stage=='held' and reg in ('V','B') and sensor=='structured_patch_5x5'))
            row,trace=episode(stage,scene,sku,reg,seed,sensor,method,protocol,cache,record)
            if record:
                save(OUT/'online'/f'{seed}_{reg}.json',trace)
            data.append(row)
    save(path,data)
    return path.name

def jobs(stages):
    return [(stage,seed,reg) for stage in stages for seed in SPLITS[stage]
            for reg in (('V','B','D') if stage not in ('raw','chain') else (None,))]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=42)
    parser.add_argument('stages',nargs='+',choices=list(SPLITS))
    args=parser.parse_args()
    assert 1<=args.workers<=44
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    for directory in ('rows','online'):
        (OUT/directory).mkdir(exist_ok=True)
    queue=jobs(args.stages)
    start=time.time()
    print(len(queue),'jobs',args.workers,'workers',flush=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        for i,key in enumerate(pool.imap_unordered(do_job,queue),1):
            if i%25==0 or i==len(queue):print(i,key,round(time.time()-start,2),flush=True)
