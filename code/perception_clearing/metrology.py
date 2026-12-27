"""Non-intervening diagnostics on a separate copy of each initial bay."""
from evaluate import *
from coral.corridor_belief import _geometry
from coral.config import LOW, CELL

def probe_cal(scene,reg,seed,sensor,row):
    """Recreate the observed Full lock. Hold it fixed and sample each additional
    camera exactly once. Live trials can abstain, monitored scores cannot.
    The recorded policy order is followed by unused cameras in index order.
    """
    cfg=config(sensor)
    b=m.build_belief(cfg)
    lock=row['lock_view']
    order=row['pre_views']
    assert lock and order[0]==0 and len(order)==len(set(order))
    for v in order[:lock]:
        b.update(*frame(scene,seed,v,0,sensor)[:3])
    assert locked(b) and np.array_equal((b.center-scene.target.center)*1000,row['anchor_delta_mm'])
    mask=(physics.feasible_corridors(scene,b.center) if reg=='V' else
          b._kin & physics.collision_mask(scene,*b.center))
    assert (reg!='V' or bool(mask.any())!=row['anchor_infeasible'])
    center=b.center.copy()
    b.alarmed=True  # monitor only, cannot act
    b.guard_log.fill(0)
    counts=[]
    for t,v in enumerate(order[lock:]+sorted(set(range(13))-set(order)),lock+1):
        prior=np.logical_or.reduceat(b.prior_hits[b._unique][b._inverse],b._starts)
        b.update(*frame(scene,seed,v,0,sensor)[:3])
        live,hit,strict=b.last_trial
        assert strict and np.array_equal(center,b.center) and not (hit&~prior).any()
        counts.append(dict(view=v,order=t,online_prefix=t<=len(order),
                     trials=mask.sum(),hits=(hit&mask).sum(),
                     nominated=(prior&mask).sum(),active=(live&mask).sum(),
                     active_hits=(live&hit&mask).sum()))
    return dict(seed=seed,regime=reg,sensor=sensor,lock=lock,
                eligible=np.flatnonzero(mask),postlock=counts)

def proposal(b,d,seg,p):
    good=np.flatnonzero((seg.ravel()==TARGET)&np.isfinite(d.ravel()))
    if not len(good):return None,[0.,0]
    dirs=rays(p)[good]
    z=d.ravel()[good].astype(float)
    xyz=np.asarray(p.origin)+dirs*z[:,None]
    b._fit_target(xyz)
    # Per-return XY depth variance under pinhole back-projection, at nominal scale.
    v=(np.square(dirs[:,:2]).sum(1)*np.square(1.5+4*z*z)).sum()
    return None if b.center is None else 1000*b.center,[v,len(z)]

def repeat(scene,reg,seed,sensor,rows):
    """Independent, one-view proposals in shelf coordinates. No replication
    of a locked anchor. Probe all 13 views for equal support across policies.
    """
    cfg=config(sensor)
    views=[]
    for view in range(13):
        d,s,p,_=frame(scene,seed,view,0,sensor)
        clean=clean_surfaces(d,s)
        v1,d0=proposal(CorridorBelief(cfg),d,s,p)
        robust,d1=proposal(Robust(cfg,m.GRID[0],False),d,clean,p)
        full=robust
        if not rows['full']['first_guarded']:
            b=m.build_belief(cfg)
            full,_=proposal(b,d,clean,p)
        views.append(dict(v1=v1,robust=robust,full=full,raw_depth=d0,filtered_depth=d1))
    data={}
    for k,r in rows.items():
        obs=r['pre_views']
        to_lock=obs[:r['lock_view']]
        ss,n=np.sum([views[i]['raw_depth' if k=='v1' else 'filtered_depth'] for i in to_lock],axis=0)
        assert n>0 and r['lock_view'] is not None
        def dispersion(idx):
            pts=[views[i][k] for i in idx if views[i][k] is not None]
            return dict(n=len(pts),variance_mm2=None if len(pts)<2 else np.var(pts,axis=0,ddof=1).sum())
        data[k]=dict(registered=dispersion(range(13)),selected=dispersion(obs),
                     per_view_xy_mm=[q[k] for q in views],
                     depth_variance_mm2=cfg.noise_scale**2*ss/n,n_depth=int(n))
    return dict(seed=seed,regime=reg,sensor=sensor,data=data)

def diagnostic_job(job):
    stage,seed,reg=job
    x=json.loads((OUT/'rows'/f'{stage}_{seed}_{reg}.json').read_bytes())
    scene,sku,_=load_scene(stage,seed,reg)
    data=[]
    for s in (CORE if stage=='held' else CORE[:-1]):
        rows={r['method']:r for r in x if r['protocol']=='B' and r['sensor']==s and r['method'] in METRO}
        assert len(rows)==len(METRO)
        if stage=='cal':data.append(probe_cal(scene,reg,seed,s,rows['full']))
        else:data.append(repeat(scene,reg,seed,s,rows))
    save(OUT/'probes'/f'{stage}_{seed}_{reg}.json',data)
    return job

if __name__=='__main__':
    (OUT/'probes').mkdir(exist_ok=True)
    start=time.time()
    queue=[job for job in jobs(['cal','held']) if job[0]=='held' or job[2] in ('V','B')]
    with mp.get_context('fork').Pool(42) as pool:
        for i,key in enumerate(pool.imap_unordered(diagnostic_job,queue),1):
            if i%25==0 or i==len(queue):print(i,key,round(time.time()-start,2),flush=True)
