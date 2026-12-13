"""Emit LaTeX rows and the joint first-registration audit from archived records."""
from draw import *
import csv
from collections import Counter
def rows(name,data):
    (out/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in data))
L=[x.replace('%',r'\%').replace('×',r'$\times$').replace('–','--') for x in labs]
fmt=lambda f:'%.2f'%f
budget=[];joint=[];abc=[];detailed=[];timing=[]
for i,n in enumerate(conds):
    for k in ('v1','full'):
        arr=bay(i,k)
        vv=[r for r in arr if r[1]=='V']
        assert len(vv)==100 and len(arr)==300 and all(r[9]!=None for r in vv)
        bad=[r for r in vv if r[9]]
        close=lambda r:r[6] is not None
        success=lambda r:r[3]=='retrieved'
        def audit(group):
            return [len(group),sum(map(close,group)),sum(map(success,group))]
        for cohort in ('cal','held'):
            current=raw.get('/'.join((cohort,n,k,'B')))
            if current:
                for look,count in sorted(Counter(r[7] or 0 for r in current).items()):
                    timing.append([cohort,n,k,len(current),look,count])
        lab=L[i] if k=='v1' else ''
        a=v['m1_gum_uncertainty']['conditions'].get(n,{}).get(k)
        if a:
            u=a['U95_mm']
            assert sum(r[8]<=u for r in arr)==a['covered']
            budget.append([lab,k.title() if k=='full' else k]+[fmt(a[x+'_mm']) for x in
                  ['calibration_bias','u_A','depth_xy','U95','median','p95']]+[a['covered']])
        inside=sum(r[8]<=a['U95_mm'] for r in bad) if a else '--'
        detailed.append([n,k,*audit(bad),inside,*audit([r for r in vv if not r[9]]),*audit(vv),
                         sum(success(r) and r[5]==0 for r in bad),
                         sum(success(r) and r[5]>0 for r in bad)])
        joint.append([lab,k.title() if k=='full' else k,len(bad),inside,sum(map(close,bad)),
                      sum(close(r) and not r[9] for r in vv),sum(map(success,bad)),sum(map(success,vv))])
    x,y=[sorted(bay(i,policy),key=lambda r:r[:3]) for policy in ('full','robust')]
    assert len(x)==len({tuple(r[:3]) for r in x})==300 and [r[:3] for r in x]==[r[:3] for r in y]
    abc.append([n]+[sum(success(u) and not success(w) for u,w in zip(a,b) if u[1]==cat)
                      for cat in 'DVB' for a,b in [(x,y),(y,x)]])
rows('budget',budget);rows('joint',joint)
for name,heads,body in [('paths','sensor,policy,lost,closed_lost,retrieved_lost,lost_within_radius,retained,closed_retained,retrieved_retained,total,closed,retrieved,recovered_without_push,recovered_with_push',detailed),
                        ('registration','cohort,sensor,policy,total,first_view_or_zero_if_missing,bays',timing),
                        ('classes','sensor,D_win,D_loss,V_win,V_loss,B_win,B_loss',abc)]:
    with (out/(name+'.csv')).open('w',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n');w.writerow(heads.split(','));w.writerows(body)
def triple(z):
    return '%d / %d / %d'%(z['retrieved'],z['v_false'],z['b_detected'])
def armrow(label,arms,keys):
    return [label]+[triple(arms[k]) if k in arms else '--' for k in keys]
keys=['v1','filter','robust','corrob','full_no_lr','full','calibrated']
rows('arms',[armrow(L[i],s['protocol_B'][n]['arms'],keys) for i,n in enumerate(conds)])
extra={'0.5x_depth':'0.5$\\times$ depth','1.5x_depth':'1.5$\\times$ depth','pixel_flip_2pct':'2\\% flips',
       'pixel_flip_15pct':'15\\% flips','structured_patch_3x3':'3$\\times$3 patches','structured_patch_7x7':'7$\\times$7 patches'}
extra.update(dict(zip(conds,L)))
order=['nominal','0.5x_depth','1.5x_depth','2x_depth','3x_depth',
       *['pixel_flip_%dpct'%i for i in (2,5,10,15)],
       'structured_patch_3x3','structured_patch_5x5','structured_patch_7x7',
       'structured_patch_e3','view_persistent_3d_mislab']
assert set(order)==set(s['protocol_B'])
rows('scan',[armrow(extra[k],s['protocol_B'][k]['arms'],['v1','filter','robust','full']) for k in order])
rows('blind',[armrow(extra[k],a['arms'],['v1','filter','robust','full']) for k,a in s['blind'].items()])
rows('operating',[[extra[k]]+[triple(r) for r in a] for k,a in s['operating_curve'].items()])
cal=[]
for k,z in v['m1_calibration']['fixed_lock_and_online'].items():
    def ht(cl,k):
        r=z[cl][k];return str(r['hits'])+'/'+str(r['opportunities']) if r['opportunities'] else '--'
    cal.append([extra[k]]+[ht('clear',m) for m in ['fixed_lock_all_cameras','fixed_lock_lr_active','online_lr_active']]+
               [ht('blocked',m) for m in ['online_lr_active','strict_previous_guard_lock']])
rows('cal',cal)
rows('scale',[[size.replace('x',r'$\times$')]+[fmt(m['estimates']['throughput']['mean']) for m in methods]+
             [fmt(m['host_latency'][q]) for q in ['mean_ms','p95_ms'] for m in methods]
             for size in v['m2_scaling_5pt']['sizes']
             for methods in [[v['m2_scaling_5pt']['results'][size]['methods'][a] for a in ['PipeMatch','CORAL-v1']]]])
tot=v['m2_async_leases']['totals']
rows('radio',[[a,d['physical_starts'],d['stale_executions'],d['stale_linked_collisions_instabilities'],
               d['all_collisions_instabilities'],fmt(d['cascaded_revision_radius_pct']),fmt(d['throughput'])]
             for a in ['Naive-Async','Global-Replan-Async','Loose','Balanced','Strict'] for d in [tot[a]]])
c=read('compound_stress_3fleet')
cells=[];exposures=[]
for group,sc in zip(['SA batch','MA batch','MA dynamic'],['SA-Het/Balanced/batch','MA-Het/Balanced/batch','MA-Het/Balanced/dynamic']):
    block=[]
    for i,(n,title) in enumerate([('nominal_sync','Nominal'),('flip5_async','Flips'),('patch5_async','Patches')]):
        q=c['cells'][sc][n]
        a,p,u,g=[q['contrasts'][k] for k in ['unified_minus_baseline','perc_only_minus_baseline','unified_minus_perc_only','interaction']]
        def effect(r):return '$%+.2f$'%r['mean']
        def inter(r):return effect(r)+' (%.3f)'%r['p_holm']
        r=a['retrieval_pct']
        cells.append([group if not i else '',title,effect(r),'$[%.2f, %.2f]$'%tuple(r['ci95']),
                     effect(p['throughput']),effect(u['throughput']),effect(a['throughput']),
                     inter(g['retrieval_pct']),inter(g['throughput'])])
        for arm,m in zip(['B','L','P','U'],['baseline','lease_only','perc_only','unified']):
            d=q['arms'][m]['totals']
            block.append([title if arm=='B' else '',arm,*[d[col] for col in
                 ('completed_items','arrived_bays','v_false','v_count','stale_executions','physical_starts',
                  'stale_linked_events','all_collisions_instabilities')]])
    rows('exposure'+str(len(cells)//3),block)
rows('matrix',cells)
