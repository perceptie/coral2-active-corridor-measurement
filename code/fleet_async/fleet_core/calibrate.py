import json,sys
from pathlib import Path
import numpy as np
from coral.config import SimConfig
from .physical import Slot,NODES
from marl.env_wrapper import MIX

def slot_key(split,episode,m,g,mixture):
    rng=np.random.default_rng(np.random.SeedSequence([episode,m,g]))
    regime=str(rng.choice(list('DVB'),p=mixture))
    clutter=int(rng.integers(2,5))
    if split=='test':
        assert 8000000<=episode<8000050 or 9000000<=episode<9000050
        u=2*(episode-8000000)
        pair=(u+g)*(u+g+1)//2+g
        geom=5100000+(pair+m)*(pair+m+1)//2+m
    else:
        if split=='dev2':
            assert 460100<=episode<460116
        geom={'dev':4100000,'dev2':4200000,'train':3100000}[split]+int(rng.integers(64))
    return regime,geom,clutter,int(rng.integers(2**31))

def predictors(node):
    f=node.features
    return [1., float(f[2]), float(np.log1p(node.min_unknown)/6),
            float(node.survival),min(1.,node.views/5),min(1.,float(f[4])/30),float(node.seen_blocker)]

def collect(split):
    data=[]
    for offset in range(12):
        ep=(450100 if split=='dev' else 460100)+offset
        for m in range(18):
            bay=Slot(SimConfig(),slot_key(split,ep,m,0,MIX[list(MIX)[offset%3]]))
            hist=[]
            while not (bay.node.cert or bay.node.closed) and bay.node.raw[0] and len(hist)<8:
                hist.append(predictors(bay.node))
                bay.primitive(0,'cdg','attr')
            # Predict which public service would follow the local view sequence.
            # Unresolved prefixes at the stopping budget are right-censored.
            resolved=bay.node.closed or bay.node.cert
            data.extend([dict(x=x,y=int(bay.node.closed) if resolved else None,ep=ep) for x in hist])
        NODES.clear()
    Path(f'cal_{split}.json').write_text(json.dumps(data))
    return data

def fit():
    cleaned=[]
    for split in ['dev','dev2']:
        data=json.loads(Path(f'cal_{split}.json').read_text())
        rows=[r for r in data if r['y'] is not None]
        cleaned.append((np.array([r['x'] for r in rows]),np.array([r['y'] for r in rows]),len(data)-len(rows)))
    X,y,_=cleaned[0]
    coef=np.zeros(X.shape[1])
    penalty=np.eye(len(coef))*1.5
    penalty[0,0]=.001
    for _ in range(18):
        p=1/(1+np.exp(-X@coef))
        coef-=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+penalty,X.T@(p-y)+penalty@coef)
    out={'coef':coef.tolist(),'predictors':['intercept','blocked fraction','log1p(min unknown)/6','max survival','views/5 capped','local CDG gain/30 capped','observed blocker']}
    for split,(x,y,cens) in zip(['dev','dev2'],cleaned):
        p=1/(1+np.exp(-x@coef))
        out[split]=dict(n=len(y),censored=cens,positive_rate=float(y.mean()),brier=float(np.mean((p-y)**2)),null_brier=float(np.mean((cleaned[0][1].mean()-y)**2)))
    Path('calibration.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='fit': fit()
    else: collect(sys.argv[1])
