"""Two-step dependency search in an estimated world reconstructed exclusively from depth and labels."""
import time
import numpy as np
from coral.config import LOW,HIGH,OBSTACLE,TARGET
from coral.raycast_sensor import rays
from belief import clean_surfaces,inside_sweeps
from components import components
from shelf import DIRS
from v2 import RobustBelief
from layer1_baselines import Policy

def split_y(points):
    if np.ptp(points[:,1])<.095:return [points]
    bins=np.floor(points[:,1]/.010).astype(int)
    cells=np.unique(bins)
    if len(cells)<7:return [points]
    roof=np.array([np.quantile(points[bins==c,2],.92) for c in cells])
    front=np.array([np.quantile(points[bins==c,0],.15) for c in cells])
    features=np.c_[roof,front]
    full=np.abs(features-np.median(features,axis=0)).sum()
    best=(np.inf,None)
    for k in range(3,len(cells)-2):
        a,b=features[:k],features[k:]
        m,n=np.median(a,axis=0),np.median(b,axis=0)
        residual=np.abs(a-m).sum()+np.abs(b-n).sum()
        if np.linalg.norm(m-n)>.009 and residual<best[0]:
            best=residual,k
    cost,k=best
    if k is None or cost>.76*full:return [points]
    return [points[bins<cells[k]],points[bins>=cells[k]]]

class DAGBelief(RobustBelief):
    def __init__(self,*args,**kwargs):
        self.cloud=[]
        self.dag_ms=[]
        self.edge_counts=[]
        super().__init__(*args,**kwargs)
    def invalidate_push(self,*args):
        self.cloud=[]
        super().invalidate_push(*args)
    def update(self,d,s,p):
        clean=clean_surfaces(d,s).ravel()
        idx=np.flatnonzero((clean==OBSTACLE)&np.isfinite(d.ravel()))
        xyz=np.asarray(p.origin)+rays(p)[idx]*d.ravel()[idx,None]
        self.cloud.append(xyz)
        super().update(d,s,p)

    def objects(self):
        if not self.cloud:return []
        xyz=np.concatenate(self.cloud)
        xyz=xyz[((xyz>LOW)&(xyz<HIGH)).all(1)]
        if len(xyz)<4:return []
        dim=np.ceil((HIGH[:2]-LOW[:2])/.012).astype(int)+1
        cell=np.floor((xyz[:,:2]-LOW[:2])/.012).astype(int)
        ids=components(np.c_[cell,np.zeros(len(cell),int)],(*dim,1))
        out=[]
        for k in np.unique(ids):
            g=xyz[ids==k]
            if len(g)<5:continue
            for q in split_y(g):
                lo,hi=np.quantile(q[:,:2],[.02,.98],axis=0)
                lo-=.004
                hi+=.004
                hi[0]=max(hi[0],lo[0]+.022)
                mid=(lo+hi)/2
                half=np.maximum((hi-lo)/2,.008)
                h=np.quantile(q[:,2],.96)
                # Conservative solid completion on measured upright shelf support.
                xs=np.linspace(-half[0],half[0],max(3,int(2*half[0]/.011)+1))
                ys=np.linspace(-half[1],half[1],max(3,int(2*half[1]/.011)+1))
                zs=np.linspace(.015,max(.016,h),max(3,int(h/.014)))
                grid=np.stack(np.meshgrid(xs+mid[0],ys+mid[1],zs,indexing='ij'),axis=-1).reshape(-1,3)
                out.append((mid,half,grid))
        return out

    def plan(self):
        if self.center is None:return None
        objects=self.objects()
        if not objects:return None
        mid=np.asarray([o[0] for o in objects])
        half=np.asarray([o[1] for o in objects])
        ids=range(len(objects))
        def mask(j,delta):
            p=objects[j][2].copy()
            p[:,:2]+=delta
            return inside_sweeps(p,self.center,-.0001).any(axis=1)
        base=np.asarray([mask(j,np.zeros(2)) for j in ids])
        # Precompute endpoint sweeps and predicted motion of every candidate command.
        def access(j,d):
            radius=min(half[j]/np.maximum(abs(d),1e-8))
            end=mid[j]-d*(radius+.003)
            starts=np.column_stack((np.full(19,-.012),np.linspace(-.17,.17,19)))
            v=end-starts
            live=np.ones(len(starts),bool)
            for l in ids:
                if l==j:continue
                lengths=np.where(abs(v)>1e-9,v,1e-9)
                p=(mid[l]-half[l]-.002-starts)/lengths
                q=(mid[l]+half[l]+.002-starts)/lengths
                enter=np.maximum(np.minimum(p,q).max(axis=1),0.)
                leave=np.minimum(np.maximum(p,q).min(axis=1),1.)
                live &= enter>=leave
            return live.any()
        moves={}
        offsets=np.linspace(.08,1,13)
        for j in ids:
            for k,d in enumerate(DIRS):
                path=np.clip(mid[j]+offsets[:,None]*d*.080,LOW[:2]+half[j],HIGH[:2]-half[j])
                delta=path[-1]-mid[j]
                if np.linalg.norm(delta)<.021:continue
                contact=mid[j]-d*min(half[j]/np.maximum(abs(d),1e-9))
                if (contact<LOW[:2]-.003).any() or (contact>HIGH[:2]+.003).any():continue
                rel=np.maximum(abs(path-self.center)-half[j],0)
                if (np.linalg.norm(rel,axis=1)<self.radius+.001).any():continue
                deps=set()
                for l in ids:
                    if l==j:continue
                    gap=half[j]+half[l]-abs(path-mid[l])
                    overlap=gap.min(axis=1)
                    initial=np.min(half[j]+half[l]-abs(mid[j]-mid[l]))
                    if np.max(overlap)>.002 and not (initial>0 and overlap[-1]<0 and np.max(overlap)<=initial+.004):
                        deps.add(l)
                moves[j,k]=path,delta,deps,mask(j,delta)
        edges=sum(len(m[2]) for m in moves.values())
        self.edge_counts.append(edges)
        best=None
        initially=base.any(axis=0)
        # Conditional on the model and utility, minimize number of pushes first.
        for (j,k),(path,delta,deps,after) in moves.items():
            if len(deps)>1:continue
            sequences=[(None,None)] if not deps else [(l,h) for l in deps for h in range(len(DIRS)) if (l,h) in moves]
            for l,h in sequences:
                ended=base.copy()
                ended[j]=after
                if l is not None:
                    _,shift,prior,other=moves[l,h]
                    if prior or not access(l,DIRS[h]) or np.any(np.all(abs(path-mid[l]-shift)<half[j]+half[l]-.002,axis=1)):continue
                    ended[l]=other
                unlock=self._kin & initially & ~ended.any(axis=0)
                if not unlock.any():continue
                a,b=(j,k) if l is None else (l,h)
                travel=np.linalg.norm(delta)+(np.linalg.norm(shift) if l is not None else 0.)
                clearance=0. if l is None else float(np.min(np.max(abs(path-mid[l]-shift)-half[j]-half[l],axis=1)))
                if l is None and not access(j,DIRS[k]):continue
                score=(1 if l is None else 0,int(unlock.sum()),min(clearance,.035),-float(travel),-a,-b)
                if best is None or score>best[0]:
                    best=score,(a,b),None if l is None else (j,k)
        if best is None:return None
        _,(a,b),second=best
        action=dict(action='clear',position=[*mid[a].tolist(),.025],direction=DIRS[b].tolist())
        return action,(None if second is None else (mid[second[0]].copy(),DIRS[second[1]].copy()))

class DAGPolicy(Policy):
    def __init__(self):
        super().__init__('coral','B')
        self.pending=None
        self.plan_calls=self.chain_plans=self.second_steps=0
    def act(self,obs,b):
        action,why=super().act(obs,b)
        if action['action']=='grasp':self.pending=None
        # Re-observe after the first stroke, bind the second command to a measured cluster.
        if self.pending is not None and why!='verify_after_clear' and b.visited and action['action']!='grasp' and obs['features'][9]>=b.cfg.clear_time+b.cfg.view_time+b.cfg.grasp_time:
            old,d=self.pending
            centers=[o[0] for o in b.objects()]
            if centers:
                c=min(centers,key=lambda p:np.linalg.norm(p-old))
                if np.linalg.norm(c-old)<.045:
                    action=dict(action='clear',position=[*c.tolist(),.025],direction=d.tolist())
                    self.previous='clear'
                    self.pending=None
                    self.second_steps+=1
                    return action,'verified_dependency'
            self.pending=None
        if action['action']=='clear':
            start=time.perf_counter_ns()
            plan=b.plan()
            b.dag_ms.append((time.perf_counter_ns()-start)/1e6)
            self.plan_calls+=1
            if plan is not None:
                action,self.pending=plan
                self.chain_plans+=int(self.pending is not None)
        return action,why
