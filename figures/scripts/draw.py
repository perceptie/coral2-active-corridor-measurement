"""Regenerate all statistical figures, or compose the shelf plates with --plates."""
from pathlib import Path
import os, json, sys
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
    return plt.figure(figsize=(180/25.4,h/25.4))
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None},dpi=450)
    fig.savefig(out/(name+'.png'),dpi=175)
    plt.close(fig)
def txt(fig,x,y,text,size=8,c=ink,b=False,ha='center'):
    return fig.text(x,y,text,color=c,fontsize=size,fontweight='bold' if b else 'normal',
                    ha=ha,va='center',linespacing=1.17)
def picture(fig,x,y,w,h,a,**opts):
    ax=fig.add_axes([x,y,w,h]); ax.set_axis_off()
    ax.imshow(a,interpolation='nearest',**opts)
def plates():
    tr=read('exact_trajectories')['trajectories']
    def render(n):
        return plt.imread(out/'renders'/(n+'.png'))
    def frame(k,i):
        return next(x['frame'] for x in tr[k]['steps'] if x['frame'] and x['frame']['view']==i)
    def image_pair(f,x,y,w,h):
        depth=np.array(f['depth_m'])
        picture(fig,x,y,w,h,np.ma.masked_less_equal(depth,0),cmap='cividis',vmin=.20,vmax=.75)
        picture(fig,x+w+.004,y,w,h,f['corrupted'],cmap=ListedColormap(['white','#DDE5E9',red,blue]),vmin=0,vmax=3)
    assert tr['V']['frame0_sha256']==tr['B-1']['frame0_sha256']
    fig=sheet(83)
    for x,lab in zip([.116,.366,.631,.868],['a   Shared view 1','b   View 4','c   Gripper path 3','d   Decision']):
        txt(fig,x,.948,lab,9.5,b=True)
    f=frame('V',1)
    picture(fig,.01,.535,.21,.34,np.ma.masked_less_equal(f['depth_m'],0),cmap='cividis',vmin=.20,vmax=.75)
    picture(fig,.01,.115,.21,.34,f['corrupted'],cmap=ListedColormap(['white','#DDE5E9',red,blue]),vmin=0,vmax=3)
    txt(fig,.115,.504,'Depth (0.20–0.75 m)',7.5)
    txt(fig,.115,.081,'Observed labels',7.5)
    for k,offset,tag,scene,color,decision,detail in [
        ('V',.46,'V     Three certified','visible',green,'Grasp at view 4','35 blocked, 6 unresolved\nNo push required'),
        ('B-1',.04,'B-1    Path 3 blocked, 43 and 45 unknown','obstructed',red,'Look again','All 44 blocked at view 5\nPush, then grasp at view 9')]:
        image_pair(frame(k,4),.25,offset+.11,.116,.225)
        txt(fig,.368,offset+.069,tag,7.5,color,True)
        picture(fig,.499,offset,.265,.415,render(scene))
        txt(fig,.872,offset+.297,decision,9,color,True)
        txt(fig,.872,offset+.159,detail,8.1)
    save(fig,'fig1_pair')
    fig=sheet(72)
    chain=tr['B-2']
    steps=chain['steps']
    assert chain['seed']==2600002 and chain['clears']==2 and chain['views']==6
    assert [x['last_view'] for x in steps if x['action']['action']=='clear']==[2,3]
    assert steps[3]['reason']=='verified_dependency' and steps[1]['illustrative_blocked_sweep']['corridor']==10
    path=steps[-1]['action']['corridor']
    for j,(m,n,lab,field) in enumerate([(2,'first','a   Push the prerequisite','blocked'),
        (3,'second','b   Rebind the blocker','ambiguous'),(4,'measure','c   Measure again','ambiguous'),
        (6,'grasp',f'd   Grasp on path {path}','certified')]):
        record=frame('B-2',m)
        word='unresolved' if field=='ambiguous' else field
        sub=f"{len(record[field])} of {len(record['valid'])} {word}"
        x=j*.25
        txt(fig,x+.125,.948,lab,8.8,b=True)
        picture(fig,x+.002,.438,.246,.48,render(n))
        f=frame('B-2',m)
        image_pair(f,x+.019,.164,.104,.235)
        txt(fig,x+.125,.428,'Frame '+str(m)+'     Pushes '+str(f['epoch']),8,gray)
        txt(fig,x+.125,.10,sub,8.3,green if j==3 else ink,True)
    save(fig,'fig5_remeasure')
conds=['nominal','2x_depth','3x_depth','pixel_flip_5pct','pixel_flip_10pct',
       'structured_patch_e3','structured_patch_5x5','view_persistent_3d_mislab']
labs=['Nominal','2× depth','3× depth','5% flips','10% flips','3–5 px patches','5 × 5 patches','Persistent']
def bay(i,a):
    return raw['held/'+conds[i]+'/'+a+'/B']
def tails():
    fig=sheet(76)
    axes=fig.subplots(2,4,sharex=True,sharey=True)
    fig.subplots_adjust(left=.079,right=.988,top=.882,bottom=.183,hspace=.58,wspace=.215)
    for i,ax in enumerate(axes.flat):
        ax.set_title('abcdefgh'[i]+'   '+labs[i],loc='left',pad=4)
        ax.axhline(5,lw=.6,c=gray,ls=':')
        for a,col,ls in [('v1',red,'--'),('full',green,'-')]:
            z=np.sort([r[8] for r in bay(i,a)])
            assert len(z)==300
            ax.step(np.r_[.01,z,300],np.r_[100,100-np.arange(1,len(z)+1)*100/len(z),0],
                    where='post',color=col,lw=1.25,ls=ls,label=a)
        ax.set_xscale('log'); ax.set_xlim(.28,260); ax.set_xticks([1,10,100],['1','10','100'])
        ax.minorticks_off();ax.set_ylim(-3,103);ax.set_yticks([0,50,100])
    txt(fig,.46,.044,'First registration error (mm, log scale)',8.5)
    fig.text(.009,.54,'Bays above threshold (%)',rotation=90,va='center',fontsize=8.5)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,['CORAL-v1','Full'],ncol=2,loc='lower right',bbox_to_anchor=(.99,-.018))
    save(fig,'fig3_tails')
def differences():
    fig=sheet(68)
    axes=fig.subplots(1,4,sharex=True,sharey=True)
    fig.subplots_adjust(left=.17,right=.99,top=.87,bottom=.21,wspace=.11)
    for j,ax in enumerate(axes):
        ax.set_title(['a   Direct','b   View-resolvable','c   Blocked','d   All bays'][j])
        ax.axvline(0,color=gray,lw=.7)
        for i in range(8):
            pairs=[]
            for a in ('full','robust'):
                d={(r[0],r[1]):int(r[3]=='retrieved') for r in bay(i,a) if j==3 or r[1]=='DVB'[j]}
                pairs.append(d)
            assert pairs[0].keys()==pairs[1].keys()
            delta=100*np.mean([x-pairs[1][k] for k,x in pairs[0].items()])
            col=red if delta<-.01 else green if delta>.01 else gray
            if j==3:
                rec=s['protocol_B'][conds[i]]['paired']['full-robust']['retrieval']
                assert abs(rec['delta_pp']-delta)<1e-6
                ax.plot(rec['ci95_pp'],[-i,-i],color=col,lw=1.05)
            else:
                ax.plot([0,delta],[-i,-i],color=col,lw=.85)
            ax.plot(delta,-i,'D' if delta<0 else 'o',ms=4,color=col)
            if j!=3 and abs(delta)>.1:
                ax.text(delta+(3 if 0<delta<21 or delta<=-14 else -3),-i+.135,f'{delta:+.0f}',ha='left' if 0<delta<21 or delta<=-14 else 'right',bbox=dict(facecolor='white',edgecolor='none',pad=.1),fontsize=7.5,color=col)
        ax.set_xlim(-30,40);ax.set_xticks([-20,0,20,40])
        ax.set_ylim(-7.53,.55);ax.set_yticks(-np.arange(8),labs)
        ax.set_axisbelow(True);ax.grid(axis='y',lw=.42,c=grid);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    txt(fig,.563,.043,'Retrieval difference, Full minus always-on consensus (percentage points)',8.6)
    save(fig,'fig4_classes')
def fleet():
    fig=sheet(93); a=fig.add_axes([.255,.125,.315,.776])
    z=v['m2_sync_fleet']
    sc=list(read('fleet_async_scaling')['raw']['main'])
    names=[]
    for i,n in enumerate(sc):
        team,mix,mode=n.split('/')
        names.append(team.replace('-Bottleneck',' limit').replace('-Het','')+'   '+('dynamic' if mode=='dynamic' else {'Balanced':'balanced','View-Heavy':'views','Block-Heavy':'blocks'}[mix]))
        for k,dx,co,sym in [('main',.11,green,'o'),('blind',-.21,red,'s')]:
            if n not in z[k]:continue
            u=z[k][n]['contrasts']['PipeMatch minus CORAL-v1']['throughput']
            a.plot(u['paired_ci95'],[-i+dx]*2,c=co,lw=1.05)
            a.plot(u['delta'],-i+dx,marker=sym,markersize=3.6,mfc=co if k=='main' else 'white',mec=co)
    a.axvline(0,lw=.65,c=gray);a.set_yticks(-np.arange(16),names);a.set_ylim(-15.55,.68)
    a.spines['left'].set_visible(False); a.tick_params(axis='y',length=0)
    a.set_axisbelow(True);a.grid(axis='y',color=grid,lw=.45)
    a.set_xlabel('PipeMatch minus CORAL-v1 (items/min)')
    txt(fig,.032,.955,'a   Dispatch by fleet and workload',9,ink,True,'left')
    a.legend([Line2D([],[],marker=m,ls='',mec=c,mfc=f,ms=4) for m,c,f in [('o',green,green),('s',red,'white')]],['Main','Replication'],loc='center right',bbox_to_anchor=(1.06,1.07),fontsize=7.4,handlelength=1,ncol=2,columnspacing=.7,borderaxespad=0)
    z=v['m2_scaling_5pt']
    for j in range(2):
        ax=fig.add_axes([.684,.60-.445*j,.303,.286])
        for k,co,sty in [('PipeMatch',green,'o-'),('CORAL-v1',red,'s--')]:
            ms=[z['results'][n]['methods'][k] for n in z['sizes']]
            y=[m['estimates']['throughput']['mean'] if j==0 else m['host_latency']['mean_ms'] for m in ms]
            ax.plot(range(5),y,sty,color=co,ms=4 if k=='PipeMatch' else 6.4,mfc=co if k=='PipeMatch' else 'none',lw=1.1,label=k)
        if j==0:ax.legend(fontsize=7.3,loc='upper left')
        else:
            ax.set_yscale('log');ax.set_xlabel('Robots × bays')
            ax.set_yticks([1,2,5,10,20],['1','2','5','10','20'],fontsize=8)
            ax.minorticks_off()
        ax.set_title(['b   Throughput (items/min)','c   Time per call (ms, log scale)'][j],loc='left',pad=7)
        ax.set_xticks(range(5),[n.replace('x','×') for n in z['sizes']],rotation=28,fontsize=7.5)
        ax.grid(axis='y',color=grid,lw=.5)
    save(fig,'fig7_dispatch')
def compound():
    c=read('compound_stress_3fleet')
    fig=sheet(75); axes=fig.subplots(2,3,sharex=True)
    fig.subplots_adjust(left=.153,right=.953,top=.835,bottom=.155,hspace=.25,wspace=.32)
    for i,sensor in enumerate(['flip5_async','patch5_async']):
        arms=c['cells']['MA-Het/Balanced/dynamic'][sensor]['arms']
        txt(fig,.015,.68-i*.378,['5% flips','5 × 5 patches'][i],8.5,ink,True,'left')
        for j,ax in enumerate(axes[i]):
            if not i:ax.set_title(['a   Throughput (items/min)','b   Obsolete starts','c   Linked events'][j],pad=7)
            for names,co,sty in [(['baseline','lease_only'],red,'s--'),(['perc_only','unified'],green,'o-')]:
                def val(k):
                    d=arms[k]['totals']
                    return [d['completed_items']/100,d['stale_executions'],d['stale_linked_events']][j]
                y=list(map(val,names))
                ax.plot([0,1],y,sty,ms=4.3,lw=1.2,c=co)
                for k,num in enumerate(y):
                    if j and k==1 and num==0:continue
                    ax.text(k+(-.076 if k==0 else .076),num,f'{num:.2f}' if j==0 else str(num),
                            ha='right' if k==0 else 'left',va='center',color=co,fontsize=8.1)
            if j:ax.text(1.08,0,'0',va='center',color=ink)
            ax.set_xticks([0,1],['No lease','Lease'])
            ax.set_xlim(-.54,1.47);ax.set_ylim([0,-10,-4][j],[13,140,40][j])
            ax.set_yticks([]); ax.spines[['left','bottom']].set_visible(False)
            ax.tick_params(axis='x',length=0);ax.grid(axis='x',lw=.5,c=grid)
    fig.legend(axes[0,0].lines,['Original module','Updated module'],loc='lower center',bbox_to_anchor=(.55,-.016),ncol=2)
    save(fig,'fig8_cost')
if __name__=='__main__':
    if '--plates' in sys.argv:plates()
    else:tails();differences();fleet();compound()
