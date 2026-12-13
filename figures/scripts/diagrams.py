"""Single-slide journal figures. Add CVPR-Figure/scripts to PYTHONPATH.
Custom dual-branch and sequence layouts use the CVPR-Figure native drawing backend.
"""
from pathlib import Path
import os, subprocess, tempfile
from unittest.mock import patch
from types import SimpleNamespace
from cvprfig import pptx
from draw import green,blue,red,ink,gray,grid,out,read

def canvas(name,h,paint):
    fig=SimpleNamespace(render=lambda:None,_viewbox=(510,h),spec={},items=[],routes=[],
                        pptx_heads='native',arrow_app='powerpoint')
    def draw(deck,fig):
        def style(size,color,bold):
            return dict(font='Times New Roman',size=size,bold=bold,color=color)
        def label(x,y,w,t,c=ink,sz=9,b=False):
            deck.textbox(x,y-6,w,12,t,style(sz,c,b))
        def box(x,y,w,h,t,c=blue,fill='#F0F5FA',sz=8.5):
            deck.rect(x,y,w,h,fill,c,.75,rounded=False,label=t,tstyle=style(sz,c,False))
        def link(points,c=ink,arrow=True,dash=False,lw=.9):
            deck.polyline(points,c,lw,dash=dash,arrow_end=arrow)
        paint(deck,label,box,link)
    path=out/(name+'.pptx')
    with patch.object(pptx,'_emit_notes',draw):pptx._write(fig,str(path))
    with tempfile.TemporaryDirectory() as td:
        env=os.environ.copy()
        if Path('/System/Library/Fonts/Supplemental').exists():
            fc=Path(td)/'fonts.conf'
            fc.write_text('<fontconfig><dir>/System/Library/Fonts/Supplemental</dir></fontconfig>')
            env['FONTCONFIG_FILE']=str(fc)
        subprocess.run(['soffice','-env:UserInstallation='+Path(td).resolve().as_uri(),
                        '--headless','--convert-to','pdf','--outdir',str(out),str(path)],env=env,check=True)
    subprocess.run(['pdftoppm','-singlefile','-r','600' if name=='graphical_abstract' else '180',
                    '-png',str(path.with_suffix('.pdf')),str(out/name)],check=True)

def evidence(d,l,b,a):
    l(3,10,237,'a   Measuring a path',ink,10,True)
    l(280,10,222,'b   Using the measurement',ink,10,True)
    a([(256,2),(256,156)],gray,False,True,.6)
    b(4,32,59,33,'Depth and\nclass mask')
    b(80,32,74,33,'Fit centre and\nplace sweeps')
    b(171,32,73,33,'Test each\napproach')
    for x in [63,154]:a([(x,48.5),(x+16,48.5)])
    a([(208,65),(208,90),(152,90)],green)
    b(65,78,87,25,'Select another view',green,'#E4F4F1')
    a([(65,90),(34,90),(34,66)],green)
    l(157,101,93,'If search continues',green,8.5)
    l(2,125,245,'Ordinary fit updates with new views.',gray,8.5)
    l(2,140,245,'An alarm activates consensus and a fixed-path test.',gray,8.5)
    a([(244,48.5),(267,48.5),(267,112),(282,112)])
    a([(267,48.5),(282,48.5)])
    for i,(title,t,u) in enumerate([('Single bay','Grasp or plan\none or two pushes','Reobserve after\neach push'),
        ('Robot team','Assign a skill\nand a bay','Check locally and\nstart one service')]):
        y=32+64*i
        l(280,y-8,90,title,blue,8.5,True)
        b(283,y,90,33,t)
        a([(373,y+16.5),(403,y+16.5)])
        b(404,y,101,33,u,green,'#E4F4F1')
    l(268,144,240,'After displacement, measure the changed bay again.',green,8.5,True)
def arrival(d,l,b,a):
    l(5,10,169,'Primary request in transit',ink,10,True)
    l(180,10,145,'Bay changes',ink,10,True)
    l(325,10,181,'Fresh assignment',ink,10,True)
    for y,role in [(38,'Clearer'),(86,'Bay'),(136,'Picker')]:
        l(0,y,49,role,ink,9,True)
        a([(54,y),(506,y)],gray,True,False,.72)
    a([(70,86),(106,136)],blue)
    l(40,112,61,'Issue e',blue,8.5,True)
    b(123,27,83,22,'Move obstacle')
    a([(206,38),(224,85)],blue)
    l(110,76,78,'Epoch e',blue,9,True)
    a([(224,57),(224,149)],red,False,True,.75)
    l(230,64,94,'Epoch e + 1',red,9,True)
    a([(108,136),(270,86)],red,True,True,1.1)
    l(128,145,96,'Travel with e',red,8.5)
    l(252,105,67,'Reject e',red,9,True)
    a([(324,86),(356,136)],blue)
    l(293,127,43,'Reissue',blue,8)
    a([(366,136),(401,86)],green)
    l(394,109,100,'Start with e + 1',green,8.5,True)
    b(401,75,75,22,'Hold bay lock',green,'#E4F4F1')
    l(364,54,131,'Check version, stage and lease',green,8.5)
    l(463,66,45,'Release',gray,8)
def summary(d,l,b,a):
    l(8,13,494,'When is a grasp corridor blocked?',ink,15,True)
    l(3,35,239,'Same first view, different hidden geometry',blue,10.5,True)
    l(5,48,234,'Evaluator cutaways',gray,8.5)
    l(255,39,248,'Dynamic shelf simulation',blue,11,True)
    a([(248,29),(248,192)],gray,False,True,.7)
    for j,(img,lab,t,col) in enumerate([('visible','Grasp at view 4','Three paths certified',green),
                                        ('obstructed','Look again','Push after view 5',red)]):
        y=55+69*j
        d.picture(12,y,72,63,str(out/'renders'/(img+'.png')))
        l(90,y+19,149,lab,col,11,True);l(90,y+39,149,t,ink,10)
    l(253,59,251,'Adding leases after updating sensing and push selection',ink,9.5)
    l(259,86,79,'Disturbance',gray,9,True)
    l(340,80,76,'Stale-linked',gray,9,True);l(340,92,76,'events',gray,9,True)
    l(421,80,80,'Throughput',gray,9,True);l(421,92,80,'(items/min)',gray,9)
    a([(264,101),(500,101)],gray,False,False,.6)
    cells=read('compound_stress_3fleet')['cells']['MA-Het/Balanced/dynamic']
    for i,(name,key) in enumerate([('5% flips','flip5_async'),('5 × 5 patches','patch5_async')]):
        y=118+i*25
        p,u=[cells[key]['arms'][k]['totals'] for k in ('perc_only','unified')]
        l(258,y,79,name,ink,9.5)
        l(340,y,76,str(p['stale_linked_events'])+' to '+str(u['stale_linked_events']),green,10,True)
        l(420,y,83,'%.2f to %.2f'%(p['completed_items']/100,u['completed_items']/100),ink,9.5)
    a([(264,158),(500,158)],gray,False,False,.6)
    l(254,175,250,'3 s delay and 15% packet loss, 50 paired runs per row',gray,8.5)
canvas('fig2_evidence',160,evidence)
canvas('fig6_arrival',158,arrival)
canvas('graphical_abstract',204,summary)
