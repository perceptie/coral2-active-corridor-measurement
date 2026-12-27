"""Single-stroke search, with optional two-stroke dependency fallback."""
import time
import numpy as np
from coral.config import LOW,HIGH
from belief import inside_sweeps
from shelf import DIRS

class StagedPlanner:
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
        for depth in (0,1):
            if depth==1:
                if best is not None or not self.enable_dag:break
                self.dep_searches+=1
                started=time.perf_counter_ns()
            for (j,k),(path,delta,deps,after) in moves.items():
                if len(deps)!=depth:continue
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
            if depth==1:
                self.dep_ms.append((time.perf_counter_ns()-started)/1e6)
        if best is None:return None
        _,(a,b),second=best
        action=dict(action='clear',position=[*mid[a].tolist(),.025],direction=DIRS[b].tolist())
        return action,(None if second is None else (mid[second[0]].copy(),DIRS[second[1]].copy()))

