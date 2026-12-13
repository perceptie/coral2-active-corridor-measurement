"""Single-slide journal figures. Add CVPR-Figure/scripts to PYTHONPATH.
Observation, service and graphical abstract figures use the CVPR-Figure native drawing backend.
"""
from pathlib import Path
import os, subprocess, tempfile, sys, math
import numpy as np
from unittest.mock import patch
from types import SimpleNamespace
from cvprfig import pptx
from draw import green,blue,red,ink,gray,grid,out,read,data

def canvas(name,h,paint):
    fig=SimpleNamespace(render=lambda:None,_viewbox=(510,h),spec={},items=[],routes=[],
                        pptx_heads='native',arrow_app='powerpoint')
    def draw(deck,fig):
        def style(size,color,bold):
            return dict(font='Times New Roman',size=size,bold=bold,color=color)
        def label(x,y,w,t,c=ink,sz=9,b=False):
            deck.textbox(x,y-6,w,12,t,style(sz,c,b))
        def link(points,c=ink,arrow=True,dash=False,lw=.9):
            deck.polyline(points,c,lw,dash=dash,arrow_end=arrow)
        paint(deck,label,link)
    path=out/(name+'.pptx')
    with patch.object(pptx,'_emit_notes',draw):pptx._write(fig,str(path))
    # Preserve the transparency of the two cutaway panels in the graphical abstract.
    if name=='graphical_abstract':
        import re,zipfile
        with zipfile.ZipFile(path) as src:
            items={part:src.read(part) for part in src.namelist()}
        key='ppt/slides/slide1.xml'
        def cutaway(m):
            p=m.group(0)
            # Only the two shelf renders have an 80 pt image height.
            if b'cy="1016000"' in p:
                return re.sub(b'<a:ln .*?</a:ln>', b'<a:ln><a:noFill/></a:ln>', p)
            return p
        items[key]=re.sub(b'<p:pic>.*?</p:pic>',cutaway,items[key])
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as dst:
            for part,blob in items.items():
                dst.writestr(part,blob)
    with tempfile.TemporaryDirectory() as td:
        env=os.environ.copy()
        if Path('/System/Library/Fonts/Supplemental').exists():
            fc=Path(td)/'fonts.conf'
            fc.write_text('<fontconfig><dir>/System/Library/Fonts/Supplemental</dir></fontconfig>')
            env['FONTCONFIG_FILE']=str(fc)
        target=('pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
                '"ReduceImageResolution":{"type":"boolean","value":"false"}}')
        subprocess.run(['soffice','-env:UserInstallation='+Path(td).resolve().as_uri(),
                        '--headless','--convert-to',target,'--outdir',str(out),str(path)],env=env,check=True)
    subprocess.run(['pdftoppm','-singlefile','-r','600' if name=='graphical_abstract' else '180',
                    '-png',str(path.with_suffix('.pdf')),str(out/name)],check=True)


white='#FFFFFF'
aqua='#CDDFEC'
amber='#EB8E59'
T=read('exact_trajectories')


def voxel_returns(frame):
    c=frame['camera']
    z=np.array(frame['depth_m'])
    r,u,f=np.array(c['right_up_forward'])
    i,j=np.indices(z.shape)
    dirs=f+((j+.5-32)[...,None]*r+(23.5-i)[...,None]*u)/c['focal_px']
    xyz=c['origin']+dirs*z[...,None]
    ijk=np.floor((xyz-[0,-.18,0])/.015).astype(int)
    use=((ijk>=0)&(ijk<[24,24,18])).all(axis=-1)&(np.array(frame['filtered'])==2)
    return {tuple(p):tuple(ijk[tuple(p)]) for p in np.argwhere(use)}


def evidence(d,l,a):
    frames=[s['frame'] for s in T['trajectories']['B-1']['steps'][:5]]
    wp=(8,10,4)
    assert [f['view'] for f in frames]==[1,2,3,4,5] and frames[3]['ambiguous']==[43,45]
    assert [f['guard_log'][43] for f in frames]==[f['guard_log'][45] for f in frames]
    l(2,9,133,'a   Observations',ink,9.5,True)
    l(148,9,169,'b   Registered paths',ink,9.5,True)
    l(334,9,172,'c   Evidence by view',ink,9.5,True)
    l(6,26,58,'Depth',gray,8.5)
    l(69,26,58,'Class mask',gray,8.5)
    returns=[voxel_returns(f) for f in frames]
    hits=[[p for p,q in u.items() if q==wp] for u in returns]
    assert list(map(len,hits))==[0,0,2,4,4]
    for idx,y in [(3,35),(4,112)]:
        f=frames[idx]
        d.begin_group(f"Observation {idx+1}")
        for x,mode in [(5,'depth'),(70,'labels')]:
            d.picture(x,y,61,45.75,str(out/'sensors'/f"B-1_{idx+1}_{mode}.png"))
        for i,j in hits[idx]:
            assert f['corrupted'][i][j]==2
        r,c=np.min(hits[idx],axis=0)
        # Mark the small field of interest, and expand the exact four support pixels beside the masks.
        for x in [5,70]:
            px=x+61/64*(c-1)
            py=y+61/64*(r-1)
            d.rect(px,py,5*61/64,5*61/64,None,white,.74,rounded=False)
        a([(px+4.8,py+2),(138,y+23)],ink,False,False,.57)
        for i in range(5):
            for j in range(5):
                d.rect(138+4*j,y+13+i*4,4,4,red if (r-1+i,c-1+j) in hits[idx] else white,
                       '#B4C2C9',.29,rounded=False)
        l(5,y+54,125,f"View {idx+1}    /    Camera {f['camera']['view']}",ink,8.35)
        d.end_group((5,y,153,62))
    d.begin_group("Overhead projection of the two paths and repeated surface returns")
    xx,yy,ds=172,29,5.82
    w=ds*24
    d.rect(xx,yy,w,w,'#F5F8FA',None,0,rounded=False)
    a([(xx,yy),(xx+w,yy),(xx+w,yy+w),(xx,yy+w)],'#899FAE',False,False,1.75)
    def proj(x,y):
        return xx+x*ds/.015,yy+(12-y/.015)*ds
    sys.path.insert(0,str(data.parent/'code'/'simulator'))
    from coral.corridor_belief import _geometry,LOW,CELL,SHAPE
    anchor=frames[3]['anchor_xy_m']
    bins=np.rint((anchor-LOW[:2])*8/CELL).astype(int)
    footprints=_geometry(*bins)[0]
    cloud={tuple(q) for u in returns for q in u.values()}
    vol={k:{tuple(p) for p in np.array(np.unravel_index(footprints[k],SHAPE)).T}
         for k in (3,43,45)}
    assert wp in vol[43] and wp in vol[45] and np.ravel_multi_index(wp,SHAPE)==3640
    vol[43] |= vol[45]
    for k,fc in [(3,'#B0C9DF'),(43,'#FFEADC')]:
        for i,j in sorted({p[:2] for p in vol[k]}):
            d.rect(xx+i*ds,yy+(23-j)*ds,ds,ds,fc,white,.22,rounded=False)
            if k==43:
                d.ellipse(xx+(i+.5)*ds-.46,yy+(23.5-j)*ds-.46,.92,.92,red,None,0)
    for i,j in sorted({p[:2] for p in cloud}):
        d.rect(xx+i*ds,yy+(23-j)*ds,ds,ds,'#7F909B',white,.28,rounded=False)
    cx,cy=proj(*anchor)
    for k,col in [(3,blue),(43,red)]:
        ang=math.radians(T['grasps'][k][0])
        a([proj(0,anchor[1]-anchor[0]*math.tan(ang)),(cx,cy)],col,False,True,1.28)
    d.ellipse(cx-10.8,cy-10.8,21.6,21.6,'#F2F7FC',blue,1.04)
    a([(cx-4,cy),(cx+4,cy)],blue,False,False,1.32)
    a([(cx,cy-4),(cx,cy+4)],blue,False,False,1.32)
    l(195,41,42,'Path 3',blue,8.4,True)
    l(190,157,70,'Paths 43, 45',red,8.4,True)
    l(261,cy,41,'Fit',blue,8.4)
    vx,vy=xx+(wp[0]+.5)*ds,yy+(23.5-wp[1])*ds
    for y in [58,135]:
        a([(158,y),(164,y),(vx,vy)],'#485F71',False,False,.83)
    d.rect(vx-ds/2,vy-ds/2,ds,ds,'#F8BE3F',ink,1.1,rounded=False)
    d.end_group((158,yy,154,w))
    l(155,181,166,'Shared voxel at z = 67.5 mm',ink,8.35)
    d.begin_group("Log evidence and decisions")
    left,right,base=353,499,135
    def xp(i):
        return 361+i*31
    def yp(q):
        return base-(q+3.05)*13.95
    for value in [-2,0,2,4]:
        y=yp(value)
        a([(left,y),(right,y)],grid,False,False,.44)
        l(331,y,18,str(value).replace('-','−'),gray,8.1)
    a([(left,26),(left,base),(right,base)],ink,False,False,.63)
    l(330,26,22,'ln E',ink,8.3)
    yt=yp(-math.log(T['alpha_cert']))
    a([(left,yt),(right,yt)],gray,False,True,.75)
    l(356,yt-6,36,'ln 20',gray,8)
    for k,col in [(43,red),(3,blue)]:
        pts=[(xp(i),yp(f['guard_log'][k])) for i,f in enumerate(frames)]
        a(pts,col,False,False,1.43 if k==43 else 1.14)
        for i,(x,y) in enumerate(pts):
            before=frames[i-1]['guard_log'][k] if i else 0.
            changed=frames[i]['guard_log'][k]!=before
            assert changed==(i>=2 if k==43 else i==3)
            if k==43:
                radius=3 if changed else 3.8
                d.ellipse(x-radius,y-radius,2*radius,2*radius,col if changed else white,col,.95)
            else:
                d.rect(x-1.96,y-1.96,3.92,3.92,blue if changed else white,blue,.85,rounded=False)
    for i in range(5):
        l(xp(i)-6,143,12,str(i+1),ink,8.2)
    l(463,23,46,'43, 45',red,8.4,True)
    l(443,39,17,'3',blue,8.5,True)
    l(458,82,37,'0.852',red,8.1)
    a([(354,156),(498,156)],grid,False)
    for x,f,t in [(352,frames[3],"Observe"),(431,frames[4],"Push")]:
        cnt=f['ambiguous']
        msg=f"View 4   /   {len(cnt)} left" if cnt else f"View 5   /   {len(f['blocked'])} blocked"
        l(x,166,66,msg,ink,7.85)
        l(x,180,66,t,green if cnt else red,8.75,True)
    d.end_group((328,16,179,173))


def timing(d,l,a):
    l(0,9,198,'a   Arrival after a change of bay state',ink,9.4,True)
    l(245,9,107,'Schematic order',gray,8.25)
    a([(360,3),(360,158)],'#BBCAD1',False,False,.68)
    def bay(x,y,after):
        d.begin_group('After contact' if after else 'Before contact')
        d.rect(x,y,52,43,'#F3F6F8',None,0,rounded=False)
        a([(x,y),(x+52,y),(x+52,y+43),(x,y+43)],gray,False,False,1.6)
        d.ellipse(x+31,y+11,10.5,10.5,blue,None,0)
        d.rect(x+35,y+30,11,6,'#B4C2CF',None,0,rounded=False)
        d.rect(x+9,y+4,6,7,'#B4C2CF',None,0,rounded=False)
        d.rect(x+20,y+10,7,14,None if after else amber,red,.72,dash=after,rounded=False)
        if after:
            d.rect(x+20,y+26,7,14,amber,red,.65,rounded=False)
            a([(x+15,y+16),(x+15,y+33)],red,True,False,1.1)
        else:
            d.rect(x+2,y+14,16,5,green,None,0,rounded=False)
            a([(x+18,y+10),(x+18,y+24)],green,False,False,2.3)
        d.end_group((x,y,53,44))
    bay(98,21,False)
    bay(193,21,True)
    a([(155,42),(187,42)],gray)
    def robot(x,y,c):
        d.begin_group('Mobile base')
        for edge in [-6,4]:
            d.rect(x-4,y+edge,8,2,ink,None,0)
        d.rect(x-7,y-4.25,14,8.5,'#E4EFF3',ink,.68)
        d.ellipse(x-5,y-2.35,4.7,4.7,c,None,0)
        a([(x,y),(x+3,y-2),(x+7,y)],c,False,False,1.15)
        d.end_group((x-7,y-6,14,12))
    d.begin_group('Service admission')
    for j,(y,lab) in enumerate([(85,'Clearer'),(113,'Bay'),(142,'Incoming robot')]):
        a([(81,y),(349,y)],'#9BB0BD',True,False,.79)
        l(1,y,57,lab,ink,8.55)
        if j!=1:
            robot(68,y,green if j==0 else blue)
        else:
            a([(61,108),(75,108),(75,118),(61,118)],gray,False,False,1.44)
            d.ellipse(66,110.3,5.4,5.4,blue,None,0)
    a([(92,85),(170,85)],green,False,False,3.8)
    l(95,76,74,'Contact completed',green,8.15,True)
    a([(170,85),(170,111)],green)
    d.ellipse(167,110,6,6,green,green,.6)
    l(118,104,32,'e',blue,9,True)
    l(184,104,35,'e + 1',green,9,True)
    a([(92,142),(180,142),(227,113)],red,False,True,1.36)
    d.ellipse(89.4,139.4,5.2,5.2,white,red,.85)
    l(92,132,84,'Clear request at e',red,8.5)
    for ds in [-1,1]:
        a([(222,113+ds*5),(232,113-ds*5)],red,False,False,1.86)
    l(208,99,39,'Reject',red,8.55,True)
    a([(227,120),(240,142)],gray,True,True,.77)
    a([(240,142),(271,142),(300,113)],green,True,False,1.32)
    l(227,153,71,'Recheck at e + 1',green,8.4)
    d.ellipse(297,110,6,6,green,green,.65)
    a([(301,113),(342,113)],green,False,False,3.8)
    l(278,99,68,'Lock and start',green,8.4,True)
    d.end_group((1,66,349,96))
    d.begin_group('Observed starts in the radio experiment')
    l(366,9,141,'b   Dynamic replenishment',ink,9.35,True)
    l(366,26,141,'3 s delay   /   15% loss',gray,8.4)
    x0=378
    rc=read('fleet_async_scaling')['raw']['radio']['MA-Het/Balanced/dynamic@3s/15%']
    for i,method in enumerate(['Naive-Async','Balanced']):
        case=rc[method]
        old,count=[int(np.asarray(case[k]).sum()) for k in ('stale_executions','physical_starts')]
        assert np.asarray(case['physical_starts']).size==50
        co=[red,green][i]
        y=63+i*40
        a([(x0,y),(x0+116,y)],grid,False,False,1.45)
        l(367,y-12,64,method,ink,8.55,True)
        l(441,y-12,62,f'{old} / {count:,}',co,8.75)
        x=x0+116*(100*old/count)/4
        if old:
            a([(x0,y),(x,y)],co,False,False,1.5)
        if i==0:
            d.ellipse(x-3,y-3,6,6,white,co,1.35)
        else:
            d.rect(x-3,y-3,6,6,co,co,.9,rounded=False)
    a([(x0,116),(x0+116,116)],ink,False,False,.66)
    for i in range(5):
        x=x0+i*29
        a([(x,116),(x,119)],ink,False,False,.6)
        l(x-5,125,10,str(i),gray,8.2)
    l(364,138,145,'Obsolete physical starts (%)',ink,8.5)
    l(364,153,145,'50 runs per policy',gray,8.15)
    d.end_group((365,3,141,156))


def overview(d,l,a):
    l(3,10,256,'Same centre error at view 4 (2.02 mm)',ink,11.9,True)
    l(269,10,238,'Reassignment and admission under a lease',ink,11.7,True)
    a([(264,4),(264,200)],'#ABBDC8',False,False,.83)
    l(3,36,73,'View 1',ink,10.25,True)
    for k,t in enumerate(['depth','labels']):
        d.picture(6,49+k*63,69,51.75,str(out/'sensors'/('V_1_'+t+'.png')))
    l(0,178,82,'Depth and labels',gray,9.8)
    for y,n in [(61,'direct'),(149,'blocked')]:
        d.begin_group(n)
        a([(77,106),(88,y),(95,y)],gray,False,False,1.04)
        d.picture(88,y-40,94.43,80,str(out/'renders'/(n+'.png')))
        d.end_group((76,y-40,108,81))
    l(177,50,80,'Grasp at 4',green,11.3,True)
    l(177,68,80,'Via path 3',gray,10)
    a([(178,103),(256,103)],grid,False,False,.7)
    l(174,129,85,'Observe at 4',red,11.2,True)
    l(174,144,85,'Push at 5',ink,10.25)
    l(174,159,85,'Grasp at 9',green,10.25)
    l(3,196,254,'Dashed path 3 tested offline at view 5',gray,9.75)
    z=read('compound_stress_3fleet')['cells']['MA-Het/Balanced/dynamic']
    d.begin_group("Lease comparison")
    l(271,30,235,'Replenishment   /   3 s delay   /   15% loss',gray,10.4)
    for x,style,lab,co in [(301,'s','P · No lease',blue),(403,'o','U · Lease',green)]:
        if style=='s':
            d.rect(x-3,44,6,6,white,co,1.35,rounded=False)
        else:
            d.ellipse(x-3.5,43.5,7,7,co,None,0)
        l(x+6,47,66,lab,co,10.5,True)
    for k,(x,length,lo,hi) in enumerate([(342,59,0,30),(433,60,9.5,11.5)]):
        l(x-13,69,length+26,['Linked events','Items/min'][k],ink,10.7,True)
        for i,sensor in enumerate(['flip5_async','patch5_async']):
            if k==0:
                l(266,96+41*i,61,['5% flips','5 × 5 patch'][i],ink,10.3)
            g=z[sensor]['arms']
            y=96+41*i
            vs=[g[tag]['totals']['stale_linked_events'] if not k else g[tag]['totals']['completed_items']/100
                    for tag in ['perc_only','unified']]
            xp=[x+length*(v-lo)/(hi-lo) for v in vs]
            a([(x,y),(x+length,y)],grid,False,False,.9)
            a([(xp[0],y),(xp[1],y)],gray,False,False,1.15)
            d.rect(xp[0]-3.2,y-3.2,6.4,6.4,white,blue,1.35,rounded=False)
            d.ellipse(xp[1]-3.35,y-3.35,6.7,6.7,green,green,.66)
            for j,v in enumerate(vs):
                l(xp[j]-15,y+(-10 if j==0 else 10),30,f'{v:.2f}' if k else str(v),[blue,green][j],9.9)
    l(273,170,231,'Events linked to obsolete pushes or grasps',gray,9.9)
    l(273,186,231,'50 pairs per row    /    Items axis 9.5–11.5',gray,9.9)
    d.end_group((266,22,242,174))


if __name__=='__main__':
    for name,height,painter in [('fig2_measurement',191,evidence),('fig7_admission',163,timing),
                                ('graphical_abstract',204,overview)]:
        if len(sys.argv)==1 or name in sys.argv[1:]:
            canvas(name,height,painter)
