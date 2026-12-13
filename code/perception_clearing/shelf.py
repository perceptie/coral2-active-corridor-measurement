"""Unfiltered scenes, shape-aware extraction, evaluator-only depth-two reachability."""
from functools import lru_cache
from math import sin,cos
import numpy as np
import coral.physics_push_grasp as phys
from coral.scene_3d import Body,Scene,valid
from coral.config import LOW,HIGH,SimConfig,GRASPS,LIFT
from coral.physics_push_grasp import COS,SIN,Z,OPEN,FINGER_LENGTH
from run_layer1_single_bay import oracle_push
from v2 import RobustBelief
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
ORIGINAL_CAPTURE=phys._capture
ORIGINAL_CARRY=phys._carry_hits
ORIGINAL_COLLIDE=phys._collisions
DIRS=np.array([[0,1.],[0,-1.],[.4,np.sqrt(.84)],[.4,-np.sqrt(.84)],[.97,np.sqrt(1-.97**2)],[.97,-np.sqrt(1-.97**2)]])
CFG=SimConfig()
def capture(scene,x,y):
    b=scene.target
    if b.kind!='box':
        return ORIGINAL_CAPTURE(scene,x,y)
    dx,dy=b.x-x,b.y-y
    axial,lat=dx*COS+dy*SIN,-dx*SIN+dy*COS
    side=abs(SIN)*b.hx+abs(COS)*b.hy
    longitudinal=abs(COS)*b.hx+abs(SIN)*b.hy
    # Opposing face pair must support contact within the friction cone.
    stable=(np.minimum(abs(COS),abs(SIN))<=np.sin(np.arctan(.34)))
    return ((not(scene.retrieved or b.tipped or any(o.tipped for o in scene.clutter))) &
            stable & (abs(lat)+side<OPEN/2)&(axial<.006)&(axial>.006-FINGER_LENGTH+longitudinal)&
            (Z>b.bottom+.009)&(Z<b.bottom+b.h-.009))
def carry(x,y,target,b):
    if target.kind!='box':
        return ORIGINAL_CARRY(x,y,target,b)
    lo,hi,active=phys._range_at_z(-(x+.12)/COS,0.,Z+b.bottom-target.h-LIFT+phys.EPS,
                                 Z+b.bottom+b.h-LIFT-phys.EPS,phys.SLOPE)
    mid=(lo+hi)/2
    half=(hi-lo)/2
    dx=b.x-target.x-mid*COS
    dy=b.y-target.y-mid*SIN
    if b.kind=='cylinder':
        # Rounded rectangle versus segment, in the translating target's reference frame.
        tx,ty=b.x-target.x,b.y-target.y
        dist=np.full_like(COS,np.inf)
        for t in (lo,hi):
            dist=np.minimum(dist,np.maximum(abs(tx-t*COS)-target.hx,0)**2+np.maximum(abs(ty-t*SIN)-target.hy,0)**2)
        for hx in (-target.hx,target.hx):
            for hy in (-target.hy,target.hy):
                px,py=tx-hx,ty-hy
                u=px*COS+py*SIN
                dist=np.minimum(dist,(u-np.clip(u,lo,hi))**2+(py*COS-px*SIN)**2)
        rect=Body('box',b.x,b.y,target.hx,target.hy,b.h)
        cross=phys._rect_overlap(target.x+mid*COS,target.y+mid*SIN,COS,SIN,half,0.,rect)
        return active & (cross|(dist<(b.hx-phys.EPS)**2))
    ok=active.copy()
    for nx,ny in [(1.,0.),(0.,1.),*list(b.axes()),(-SIN,COS)]:
        ha=abs(nx)*target.hx+abs(ny)*target.hy+half*abs(nx*COS+ny*SIN)
        cs,sn=b.axes()[0]
        hb=abs(nx*cs+ny*sn)*b.hx+abs(-nx*sn+ny*cs)*b.hy
        ok &= abs(dx*nx+dy*ny)<ha+hb-phys.EPS
    return ok
def collisions(scene,x,y):
    if scene.target.kind!='box':
        return ORIGINAL_COLLIDE(scene,x,y)
    t=scene.target
    closed=2*(abs(SIN)*t.hx+abs(COS)*t.hy)
    original=phys.parts
    calls=0
    def parts(opening=None):
        return original() if opening is None else original(closed)
    with patch.object(phys,'parts',parts):
        return ORIGINAL_COLLIDE(scene,x,y)
@contextmanager
def shape_physics():
    with ExitStack() as stack:
        for name,fn in [('_capture',capture),('_carry_hits',carry),('_collisions',collisions)]:
            stack.enter_context(patch.object(phys,name,fn))
        yield

def generate(seed,sku):
    rng=np.random.default_rng(seed)
    x,y=rng.uniform(.14,.285),rng.uniform(-.075,.075)
    if sku=='mug':
        r=rng.uniform(.027,.033)
        target=Body('cylinder',x,y,r,r,rng.uniform(.095,.125))
    elif sku=='carton':
        target=Body('box',x,y,rng.uniform(.022,.026),rng.uniform(.018,.022),rng.uniform(.09,.14))
    else:
        r=rng.uniform(.016,.022)
        target=Body('cylinder',x,y,r,r,rng.uniform(.15,.20))
    s=Scene(target,[],sku)
    for _ in range(rng.integers(3,7)):
        # Sample until this object fits the shelf and previous objects; never call a method or oracle.
        while True:
            kind=rng.choice(['box','cylinder'])
            hx=rng.uniform(.013,.032)
            hy=hx if kind=='cylinder' else rng.uniform(.016,.038)
            o=Body(kind,rng.uniform(.018+hx,.352-hx),rng.uniform(-.178+hy,.178-hy),
                   hx,hy,rng.uniform(.055,.175))
            s.clutter.append(o)
            if valid(s):break
            s.clutter.pop()
    return s

def chain(seed):
    r=np.random.default_rng(seed)
    sign=r.choice((-1.,1.))
    x=r.uniform(.186,.195)
    y=r.uniform(.056,.062)
    tx=x+r.uniform(.059,.066)
    target=Body('cylinder',tx,sign*y,.030,.030,.111)
    low=r.uniform(-.096,-.091)
    high=r.uniform(.072,.079)
    hx=r.uniform(.013,.016)
    primary=Body('box',x,sign*(low+high)/2,hx,(high-low)/2,r.uniform(.104,.122))
    back_low=-.179
    back_high=low-r.uniform(.001,.003)
    secondary=Body('box',x+.009,sign*(back_low+back_high)/2,.020,(back_high-back_low)/2,r.uniform(.12,.15))
    scene=Scene(target,[primary,secondary],'chain')
    assert valid(scene)
    return scene,sign

def push(scene,index,d):
    t=scene.copy()
    o=t.clutter[index]
    before=o.center.copy()
    moved,disturbed,*_=phys.execute_clear(t,[o.x,o.y,.025],d,CFG,measure_gt=False)
    ok=bool(moved and not disturbed and not any(b.tipped for b in [t.target,*t.clutter]))
    return t,ok,float(np.linalg.norm(o.center-before))

def diagnostic(s,sign):
    guide=np.array([0.,-sign])
    direct,ok,mm=push(s,0,guide)
    first=[.97,-sign*np.sqrt(1-.97**2)]
    t,ok1,_=push(s,1,first)
    end,ok2,mm2=push(t,0,guide)
    return dict(initial=bool(phys.feasible_corridors(s).any()),direct_mm=mm*1000,
                direct_unlock=bool(phys.feasible_corridors(direct).any()),
                secondary_ok=ok1,second_mm=mm2*1000,chain_unlock=bool(ok1 and ok2 and phys.feasible_corridors(end).any()))
def classify(s):
    f=phys.feasible_corridors(s)
    if f.any():
        return ('D' if any(ok and g[0]==0 for ok,g in zip(f,GRASPS)) else 'V'),[]
    # Exhaustive BFS over six physical directions and every clutter object, allowing repeats.
    nodes=[(s,[])]
    for depth in (1,2):
        children=[]
        for state,path in nodes:
            for j in range(len(state.clutter)):
                for k,d in enumerate(DIRS):
                    t,ok,_=push(state,j,d)
                    if not ok:continue
                    acts=path+[[j,k]]
                    if phys.feasible_corridors(t).any():
                        return ('B-1' if depth==1 else 'B-2'),acts
                    if depth==1:children.append((t,acts))
        nodes=children
    return 'unsolved<=2',[]
