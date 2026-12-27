"""Regenerate all statistical figures, or compose the shelf plates with --plates."""
from pathlib import Path
import os, json, sys, csv
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[2]
data=Path(os.getenv('CORAL_DATA',root/'data'))
out=Path(os.getenv('CORAL_BUILD',root/'build'))
out.mkdir(parents=True, exist_ok=True)
def read(name):
    return json.loads((data/(name+'.json')).read_text())
audit=Path(os.getenv("CORAL_AUDIT",root/"supplementary"))
supp=data.parent/"supplementary"
s=read('single_bay_metrology')
raw=s['episode_index']['rows_by_stage_sensor_method_protocol']
v=read('verified_numbers')
ink,blue,green,red,gray,grid='#192E41','#225983','#00736B','#B64621','#526572','#D7DFE3'
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],
  'font.size':8,'axes.titlesize':9,'axes.titleweight':'bold','axes.spines.top':False,
  'axes.spines.right':False,'axes.edgecolor':ink,'axes.linewidth':.6,'xtick.color':ink,
  'ytick.color':ink,'text.color':ink,'axes.labelcolor':ink,'xtick.major.size':2.4,
  'ytick.major.size':2.4,'xtick.major.width':.6,'ytick.major.width':.6,
  'pdf.fonttype':42,'mathtext.fontset':'stix','legend.frameon':False})
def sheet(h):
    return plt.figure(figsize=(183/25.4,h/25.4))
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None},dpi=600)
    fig.savefig(out/(name+'.png'),dpi=177)
    plt.close(fig)
def txt(fig,x,y,text,size=8,c=ink,b=False,ha='center'):
    return fig.text(x,y,text,color=c,fontsize=size,fontweight='bold' if b else 'normal',
                    ha=ha,va='center',linespacing=1.17)
def picture(fig,x,y,w,h,a,**opts):
    ax=fig.add_axes([x,y,w,h]); ax.set_axis_off()
    ax.imshow(a,interpolation='nearest',**opts)

def rows(p):
    with p.open(newline='') as handle:
        return list(csv.DictReader(handle))


def indexed(sensor,method,regime):
    g=[r for r in raw[f'held/{sensor}/{method}/B'] if r[1]==regime]
    assert len(g)==len(set(r[0] for r in g))==100
    return g


def guides(ax,axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,lw=.45,c=grid)


def geometry():
    fig=sheet(61)
    ax=fig.add_axes([.068,.207,.235,.635])
    rr=[r for r in rows(audit/'radial_by_bay.csv') if int(r['retained']) and int(r['lost'])]
    assert len(rr)==96
    x,y=np.array([[float(r['min_lost_mm']),float(r['max_retained_mm'])] for r in rr]).T
    ax.set(xscale='log',yscale='log',xlim=(1,210),ylim=(.25,30))
    ax.set_xticks([1,3,10,30,100],['1','3','10','30','100'])
    ax.set_yticks([.3,1,3,10,30],['0.3','1','3','10','30'])
    ax.minorticks_off()
    ax.set(xlabel='Smallest error with loss (mm)',ylabel='Largest error with retention (mm)')
    ax.plot([1,30],[1,30],lw=.8,ls=(0,(4,2)),color=gray)
    good=(y<x)
    assert (~good).sum()==10 and (x!=y).all()
    ax.scatter(x[good],y[good],s=14,c='#7D96AB',edgecolors='white',linewidths=.41)
    ax.scatter(x[~good],y[~good],s=28,marker='^',c=red,edgecolors='white',linewidths=.48)
    ax.text(.966,.93,'10 reversals',transform=ax.transAxes,ha='right',va='top',color=red)
    txt(fig,.18,.948,'a   Within-bay ordering',9,b=True)
    ax=fig.add_axes([.412,.207,.213,.51])
    pos={(r['seed'],r['sensor']):np.hypot(float(r['dx_mm']),float(r['dy_mm']))
         for r in rows(supp/'positions.csv')}
    bins=np.zeros((3,3),int)
    for r in rows(audit/'geometry_by_fit.csv'):
        e=pos[r['seed'],r['sensor']]
        i=0 if e<6 else 1 if e<np.hypot(36,14.5) else 2
        j=0 if int(r['feasible']) else 1 if int(r['capture']) else 2
        bins[i,j]+=1
    assert bins.sum()==len(pos)==1400
    colors=[green,'#E68350',blue]
    for j,c in enumerate(colors):
        ax.barh([2,1,0],bins[:,j],left=bins[:,:j].sum(axis=1),color=c,
                height=.60,edgecolor='white',linewidth=.54,hatch=[None,'////','..'][j])
    ax.set_yticks([2,1,0],[r'$e<6$',r'$6\leq e<H$',r'$e\geq H$'])
    ax.set_xticks([0,250,500,750,1000])
    ax.set_xlim(0,1020)
    ax.set_xlabel('First fits in V bays')
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)
    ax.text(bins[0,0]/2,2,str(bins[0,0]),ha='center',va='center',color='white',fontweight='bold')
    ax.annotate(str(bins[0,1]),(bins[0,0]+bins[0,1]/2,1.72),xytext=(0,-8),textcoords='offset points',
                color=red,fontweight='bold',ha='center',va='top',arrowprops={'arrowstyle':'-','color':red,'lw':.6})
    for i in [1,2]:
        ax.text(bins[i].sum()+24,2-i,'n = '+str(bins[i].sum()),color=ink,va='center')
    txt(fig,.491,.948,'b   Physical test by error (mm)',9,b=True)
    ax.legend([Patch(fc=c,ec='white',hatch=[None,'////','..'][j]) for j,c in enumerate(colors)],
              ['Retained','Collision','No capture'],ncol=3,fontsize=7.5,columnspacing=.86,handletextpad=.35,
              loc='center',bbox_to_anchor=(.40,1.19),handlelength=1.35)
    ax=fig.add_axes([.73,.207,.252,.635])
    for k,c,ls,label in [('full',green,'-','Full'),('v1',blue,'--','v1')]:
        z=np.sort([r[8] for r in raw[f'held/structured_patch_5x5/{k}/B']])
        assert len(z)==300 and np.max(z)<180
        ax.step(np.r_[0,z,180],np.r_[100,100-np.arange(1,len(z)+1)/3,0],where='post',
                label=label,c=c,lw=1.45,ls=ls)
    ax.axhline(5,lw=.65,c=gray,ls=':',zorder=0)
    ax.set(xlim=(-3,182),ylim=(-2,103),xticks=[0,45,90,135,180],yticks=[0,25,50,75,100])
    ax.set(xlabel='Error threshold (mm)',ylabel='Bays above threshold (%)')
    ax.legend(loc='upper right',handlelength=2.3)
    txt(fig,.85,.948,'c   Fixed 5 × 5 patches',9,b=True)
    save(fig,'fig3_registration')


def interval(ax,mu,lo,hi,y,c,sym='o',filled=True):
    ax.plot([lo,hi],[y,y],lw=1.06,c=c,zorder=2)
    ax.plot([lo,hi],[y,y],marker='|',ms=3.7,mew=.72,ls='',c=c,zorder=3)
    ax.plot(mu,y,marker=sym,ms=4.3 if sym!='s' else 3.9,mec=c,mfc=c if filled else 'white',mew=.95,
            zorder=4)


def recovery():
    fig=sheet(56)
    txt(fig,.035,.939,'a   Depth noise in V bays',9,b=True,ha='left')
    txt(fig,.719,.939,'b   Transient labels in B bays',9,b=True,ha='left')
    for i,name in enumerate(['0.5x_depth','nominal','1.5x_depth','2x_depth','3x_depth']):
        ax=fig.add_axes([.064+i*.116,.206,.096,.526])
        ax.set(xlim=(-.28,1.28),ylim=(-3,103))
        guides(ax,'y')
        for method,c,style,face,label in [('robust',blue,'s--','white','Robust'),('full',green,'o-',green,'Full')]:
            r=indexed(name,method,'V')
            start=sum(a[9]==0 for a in r)
            end=sum(a[3]=='retrieved' for a in r)
            ax.plot([0,1],[start,end],style,lw=1.45,c=c,mfc=face,ms=5.9 if method=='robust' else 3.9,
                    mew=1.05,label=label)
            if i==4:
                for x,q in enumerate([start,end]):
                    ax.text(x,q+(9 if method=='robust' and x==0 or method=='full' and x==1 else -10),
                            str(q),ha='center',va='center',fontsize=7.8,color=c)
        ax.set_yticks([0,25,50,75,100])
        ax.set_xticks([0,1],['K','Y'])
        ax.tick_params(axis='x',length=0)
        ax.set_title(['0.5×','1×','1.5×','2×','3×'][i],fontsize=8.4,pad=4)
        if not i:
            ax.set_ylabel('Bays out of 100')
            h,l=ax.get_legend_handles_labels()
            fig.legend(h[::-1],l[::-1],bbox_to_anchor=(.616,.939),loc='center right',ncol=2,
                       handlelength=1.95,columnspacing=1.35)
        else:
            ax.tick_params(axis='y',left=False,labelleft=False)
            ax.spines['left'].set_visible(False)
    txt(fig,.341,.048,'K   Path retained at first fit                      Y   Target retrieved',8.2)
    a=fig.add_axes([.757,.206,.216,.581])
    a.axvline(0,lw=.75,c=gray,zorder=1)
    z=rows(supp/'paired_results.csv')
    for i,n in enumerate(['pixel_flip_5pct','pixel_flip_10pct','structured_patch_e3','structured_patch_5x5']):
        q,=[r for r in z if (r['study'],r['scenario'],r['condition'],r['stratum'],r['lhs'],r['rhs'],r['metric'])
                     ==('bay','held',n,'B','full','robust','retrieval')]
        interval(a,*[float(q[k]) for k in ('delta','ci95_low','ci95_high')],3-i,red)
    a.set(xlim=(-35,4),xticks=[-30,-20,-10,0],ylim=(-.6,3.6))
    a.set_yticks([3,2,1,0],['5% flips','10% flips','3–5 px patches','5 × 5 patches'])
    guides(a,'y')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0)
    a.set_xlabel('Full − Robust retrieval (pp)')
    save(fig,'fig4_recovery')


def fleet():
    fig=sheet(60)
    txt(fig,.019,.941,'a   Dispatch by team and workload',9,b=True,ha='left')
    txt(fig,.764,.941,'b   Joint scaling',9,b=True,ha='left')
    f=v['m2_sync_fleet']
    z=v['m2_scaling_5pt']
    key='PipeMatch minus CORAL-v1'
    teams=['MA-Het','Picker-Bottleneck','SA-Het','Clearer-Bottleneck','Scout-Bottleneck','Skewed-MA']
    labs=['MA','Picker limited','SA','Clearer limited','Scout limited','Skewed MA']
    seen={'main':set(),'blind':set()}
    for i,mode in enumerate(['Balanced/batch','Block-Heavy/batch','View-Heavy/batch','Balanced/dynamic','scale']):
        a=fig.add_axes([.135+.149*i if i<4 else .814,.203,.132 if i<4 else .17,.561])
        a.set(xlim=(-1.40,1.40),xticks=[-1,0,1],ylim=(-.55,5.55 if i<4 else 4.55))
        a.spines['left'].set_visible(False)
        a.tick_params(axis='y',length=0,labelleft=i in [0,4])
        a.axvline(0,color='#90A4AF',lw=.81)
        a.set_title(['Balanced','B-heavy','V-heavy','Dynamic','Robots × bays'][i],fontsize=8.1,pad=5)
        guides(a,'y')
        if mode=='scale':
            a.set_yticks(-np.arange(5)+4,[k.replace('x',' × ') for k in z['sizes']])
            for j,sz in enumerate(z['sizes']):
                pair=z['results'][sz]['contrasts'][key]['throughput']
                interval(a,pair['delta'],*pair['crossed_ci95'],4-j,red,'D')
        else:
            a.set_yticks(-np.arange(6)+5,labs)
            for j,team in enumerate(teams):
                n=team+'/'+mode
                for k,co,m,dy in [('main',blue,'o',.17),('blind',green,'s',-.17)]:
                    if n not in f[k]:
                        continue
                    seen[k].add(n)
                    pair=f[k][n]['contrasts'][key]['throughput']
                    interval(a,pair['delta'],*pair['paired_ci95'],5-j+(dy if n in f['blind'] else 0),
                             co,m,k=='main')
    for k in seen:
        assert seen[k]==set(f[k])
    fig.legend([Line2D([],[],marker=m,ls='',mec=c,mfc=fc,ms=4) for m,c,fc in
                [('o',blue,blue),('s',green,'white')]],['Main','Replication'],
               loc='center',bbox_to_anchor=(.573,.941),ncol=2,handlelength=1,handletextpad=.35,
               columnspacing=1.3)
    txt(fig,.521,.054,'PipeMatch − CORAL-v1 throughput (items/min)',8.6)
    save(fig,'fig6_fleet')


def compound():
    fig=sheet(50)
    z=read('compound_stress_3fleet')['cells']['MA-Het/Balanced/dynamic']
    y=[3.45,2.45,1,0]
    for i,lab in enumerate(['5% flips','5 × 5 patches']):
        txt(fig,.061,.238+(2.95-2.45*i)*.132,lab,8.1,b=True)
    for j,lab in enumerate(['a   Items/min','b   Obsolete starts','c   Linked events','d   All events / starts']):
        w=[.174,.151,.140,.234][j]
        x=[.186,.388,.566,.743][j]
        txt(fig,x+w/2,.937,lab,8.8,b=True)
        a=fig.add_axes([x,.149,w,.59])
        a.set(ylim=(-.52,3.97))
        if j==3:
            a.set_axis_off()
            a.set_xlim(0,1)
            txt(fig,x+.22*w,.792,'No lease',8)
            txt(fig,x+.78*w,.792,'Lease',8)
        else:
            a.set_yticks(y,['P  →  U','B  →  L']*2)
            a.set_xlim([-.4,-7,-2][j],[12.4,132,31][j])
            a.set_xticks([[0,3,6,9,12],[0,40,80,120],[0,10,20,30]][j])
            a.spines['left'].set_visible(False)
            a.tick_params(axis='y',length=0,labelleft=j==0,pad=5)
            guides(a,'y')
        for i,name in enumerate(('flip5_async','patch5_async')):
            for k,(left,right,c) in enumerate([('perc_only','unified',green),('baseline','lease_only',blue)]):
                r=y[2*i+k]
                values=[]
                for h,arm in enumerate([left,right]):
                    d=z[name]['arms'][arm]['totals']
                    if j==3:
                        a.text(.22+.56*h,r,f"{d['all_collisions_instabilities']} / {d['physical_starts']}",
                               color=c,ha='center',va='center',fontsize=8)
                    else:
                        values.append([d['completed_items']/100,d['stale_executions'],d['stale_linked_events']][j])
                if j==3:
                    continue
                a.plot(values,[r,r],c=c,lw=1.2)
                a.plot(values[0],r,'s',mec=c,mfc='white',ms=6.1,mew=1.0)
                a.plot(values[1],r,'o',mec=c,mfc=c,ms=3.75)
    fig.legend([Line2D([],[],marker=m,mec=ink,mfc=f,ls='',ms=siz) for m,f,siz in
                [('s','white',5.5),('o',ink,4)]],['No lease','Lease'],loc='center',bbox_to_anchor=(.373,.794),
               ncol=2,handlelength=1,handletextpad=.45,columnspacing=1.55)
    save(fig,'fig8_cost')


def sensors():
    """Prepare only observed arrays. Keep the same range and class colours on all plates."""
    tr=read('exact_trajectories')['trajectories']
    for name in ['depth_m','corrupted','filtered','raw','camera']:
        assert tr['V']['steps'][0]['frame'][name]==tr['B-1']['steps'][0]['frame'][name]
    assets=out/'sensors'
    assets.mkdir(exist_ok=True)
    cm=LinearSegmentedColormap.from_list('axial',['#17253C','#275682','#388996','#90BCB2','#F0DA97'])
    lab=ListedColormap(['white','#DAE3E9','#CA552C','#14649C'])
    for k in ['V','B-1','B-2']:
        for step in tr[k]['steps']:
            f=step['frame']
            if not f:
                continue
            key=k+'_'+str(f['view'])
            for typ in ['depth','labels']:
                if typ=='depth':
                    a=np.array(f['depth_m'])
                    rgb=cm(np.clip((a-.20)/.55,0,1))
                    rgb[a==0]=1
                else:
                    rgb=lab(np.array(f['corrupted'],int))
                assert rgb.shape[:2]==(48,64)
                plt.imsave(assets/(key+'_'+typ+'.png'),rgb.repeat(10,0).repeat(10,1))


def plates():
    sensors()
    tr=read('exact_trajectories')['trajectories']
    def render(x,y,w,h,n):
        a=plt.imread(out/'renders'/(n+'.png'))
        i,j=np.nonzero(a[:,:,3]>.5)
        arr=a[max(0,i.min()-3):i.max()+4,max(0,j.min()-3):j.max()+4]
        picture(fig,x/W,y/H,w/W,h/H,arr)
    def label(x,y,t,sz=8.4,c=ink,b=False):
        txt(fig,x/W,y/H,t,sz,c,b)
    def obs(x,y,w,k,typ):
        ax=fig.add_axes([x/W,y/H,w/W,.75*w/H])
        ax.imshow(plt.imread(out/'sensors'/(k+'_'+typ+'.png')),interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set(visible=True,linewidth=.35,color='#91A3AD')
    def rule(x0,y0,x1,y1,co=grid,lw=.7):
        fig.add_artist(Line2D([x0/W,x1/W],[y0/H,y1/H],color=co,lw=lw,transform=fig.transFigure))
    def head(x,t):
        label(x,H-3.1,t,9.25,b=True)
    W,H=183,80
    fig=sheet(H)
    head(18,'a   Shared view 1')
    head(76,'b   View 4')
    head(132,'c   Path 3')
    head(166.5,'d   Action')
    obs(1,41.5,35,'V_1','depth')
    obs(1,10.5,35,'V_1','labels')
    for y,t in [(39.0,'Depth'),(8,'Class mask')]:
        label(18.5,y,t,7.9,gray)
    for k,y,name in [('V',57,'direct'),('B-1',20,'blocked')]:
        rule(38,38.5,41,y,gray,.74)
        rule(41,y,42.5,y,gray,.74)
        label(45.9,y,k,8.7,ink,True)
        obs(50,y-8.6,27.2,k+'_4','depth')
        obs(78.3,y-8.6,27.2,k+'_4','labels')
        z=tr[k]['steps'][3]['frame']
        nd=len(z['ambiguous'])
        nc=len(z['certified'])
        label(77.8,y-11.75,f'{nc} paths certified' if nc else f'{nd} paths unresolved',8.15,green if nc else red)
        render(110,y-14,42,31.5,name)
        label(131,y-16.35,'Executed at 4' if nc else 'Test pose at 5',8,green if nc else red)
    rule(50,38.5,181,38.5)
    label(167,58,'Grasp',10,green,True)
    label(167,52.5,'View 4',8.1,gray)
    label(167,24.6,'Observe',9.8,red,True)
    label(167,18.4,'Push at 5',8.4)
    label(167,13.6,'Grasp at 9',8.4,green)
    save(fig,'fig1_divergence')
    H=63
    fig=sheet(H)
    chain=tr['B-2']['steps']
    for i,(n,idx) in enumerate(zip(['move1','move2','updated','take'],[1,3,5,7])):
        x=1+i*35.6
        step=chain[idx]
        f=step['frame']
        key='B-2_'+str(f['view'])
        head(x+16.8,'abcd'[i]+'   View '+str(f['view']))
        render(x,26.2,33.8,30.7,n)
        obs(x+.35,11.7,16,key,'depth')
        obs(x+17.35,11.7,16,key,'labels')
        if i<2:
            a,b=[step[k]['clutter'][1-i] for k in ['scene_before','scene_after']]
            dist=np.hypot(a['x']-b['x'],a['y']-b['y'])*1e3
            label(x+16.8,6.5,f'Push {i+1}   {dist:.1f} mm',8.3,ink,True)
        elif i==2:
            label(x+16.8,6.5,f"{len(f['ambiguous'])} unresolved",8.3,gray,True)
        else:
            label(x+16.8,6.5,'Grasp via path '+str(step['action']['corridor']),8.3,green,True)
    rule(143,2,143,H-2)
    head(163.4,'e   Command points')
    d=np.subtract(chain[3]['action']['position'][:2],chain[3]['pending_before'][0])*1000
    a=fig.add_axes([145/W,36.6/H,36/W,19/H])
    a.set(xlim=(-2.4,2.6),ylim=(-2.38,.45),aspect='equal')
    a.set_axis_off()
    a.plot([0,d[0]],[0,d[1]],ls='--',lw=.98,color=gray)
    a.plot(0,0,'o',ms=5.3,mew=1.1,mfc='white',mec=blue)
    a.plot(*d,'o',ms=5.4,color=green)
    a.text(-.33,0,'Queued',ha='right',va='center',color=blue)
    a.text(d[0]+.3,d[1],'Updated',ha='left',va='center',color=green)
    a.text(.46,-.98,f'{np.linalg.norm(d):.2f} mm',ha='left',va='center',fontsize=8.5)
    rule(146,32,181,32)
    label(163.5,28.2,'f   Seed 2600000',8.8,ink,True)
    for y,num,t,c in [(22,'2','Miss',gray),(16.8,'4–6','Contact',ink),(11.6,'7','Abort',red)]:
        label(154,y,num,8.25,c)
        label(169.5,y,t,8.25,c,t=='Abort')
    save(fig,'fig5_clearance')


if __name__=='__main__':
    if '--plates' in sys.argv:
        plates()
    elif '--sensors' in sys.argv:
        sensors()
    else:
        geometry()
        recovery()
        fleet()
        compound()
