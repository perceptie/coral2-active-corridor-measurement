import json
from functools import lru_cache
import numpy as np
from .core import ROOT,predictors,write,slot_key,Slot,prime
from marl.env_wrapper import MIX
from coral.config import SimConfig
def features(n):
    f=n.features
    return np.array(predictors(n)+[np.log1p(max(0,float(x))) for x in (f[1],f[3],f[5],f[6],f[7],f[8],n.min_unknown,n.blk)]+[float(n.clears>0),n.views<2,n.views==2],float)
def dataset(split,base,nep):
    samples=[]
    for j in range(nep):
        prime(base+j)
        for m in range(18):
            s=Slot(SimConfig(),slot_key(split,base+j,m,0,MIX[['Balanced','View-Heavy','Block-Heavy'][j%3]]))
            for _ in range(22):
                n=s.node
                if n.status!='active' or n.cert:break
                if n.closed:
                    if not n.raw[1]:break
                    s.primitive(1,'cdg','attr');continue
                if not n.raw[0]:break
                x=features(n)
                s.primitive(0,'cdg','attr');n=s.node
                y=2 if n.status=='active' and n.cert and n.raw[2] else 1 if n.status=='active' and n.closed and n.raw[1] else 0
                samples.append((x,y,j))
    return np.stack([s[0] for s in samples]),np.array([s[1] for s in samples]),np.array([s[2] for s in samples])
def softmax(u):
    v=np.exp(u-u.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
def train():
    X,y,ids=dataset('dev',450100,16)
    mean=X.mean(0);std=np.maximum(X.std(0),.03);mean[0]=0.;std[0]=1.
    Z=(X-mean)/std
    Y=np.eye(3)[y];w=np.zeros((Z.shape[1],3));step=1/(np.linalg.norm(Z,2)**2/len(Z)+.01)
    for _ in range(2100):
        reg=.003*w;reg[0]=0
        w-=step*(Z.T@(softmax(Z@w)-Y)/len(Z)+reg)
    XX,yy,_=dataset('dev2',460100,12)
    res={}
    for split,x,t in [('dev1',X,y),('dev2',XX,yy)]:
        a=softmax(((x-mean)/std)@w)
        goal=a[:,1:].argmax(1)+1
        valid=a[np.arange(len(a)),goal]>=.75
        res[split]=dict(n=len(t),class_counts=np.bincount(t,minlength=3).tolist(),offers=int(valid.sum()),correct=int((goal[valid]==t[valid]).sum()),brier=float(np.mean(np.sum((a-np.eye(3)[t])**2,axis=1))),per_skill=[dict(offers=int((valid&(goal==k)).sum()),correct=int((valid&(goal==k)&(t==k)).sum())) for k in (1,2)])
    write('posterior.json',dict(mean=mean.tolist(),std=std.tolist(),w=w.tolist(),diagnostics=res,threshold=.75,classes=['no immediate service','closed -> Clear','certified -> Grasp'],training='dev1 450100..450115; dev2 460100..460111 verification only'))
@lru_cache(maxsize=1)
def weights():
    j=json.loads((ROOT/'posterior.json').read_text())
    return tuple(np.array(j[k]) for k in ('mean','std','w'))
def coded(n):
    if n.cert or n.closed:return .5
    mu,sd,w=weights();a=softmax(((features(n)-mu)/sd)@w)
    # Only an immediately executable successor receives a non-neutral signed confidence.
    return max(.5,a[1]) if a[1]>=a[2] else 1-max(.5,a[2])
if __name__=='__main__':train()
