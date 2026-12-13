"""Continuous, upright rigid-body tabletop model; yaw-indexed, level parallel jaws.

Insertion and withdrawal translate along a pitched line. For each horizontal
prism and each obstacle's vertical slab, clipping the translation parameter to
z overlap leaves a single oriented rectangle in the horizontal plane.
"""
from dataclasses import dataclass
import numpy as np

from .config import (LOW,HIGH,GRASPS,LIFT,FINGER_LENGTH,FINGER_THICK,PALM_DEPTH,
                     SimConfig)
from .scene_3d import contact, WALLS, valid, Body, Scene

@dataclass(frozen=True)
class GraspPose:
    x: float
    y: float
    index: int

PARAM = np.asarray(GRASPS)
COS,SIN = np.cos(np.deg2rad(PARAM[:,0])),np.sin(np.deg2rad(PARAM[:,0]))
SLOPE = np.tan(np.deg2rad(PARAM[:,1]))
Z,OPEN = PARAM[:,2],PARAM[:,3]
EPS = 1e-9

def parts(opening=OPEN):
    """(axial minimum, maximum, lateral centre, lateral halfwidth, z halfheight)."""
    tip = .006
    rear = tip-FINGER_LENGTH
    return ((rear,tip,(opening+FINGER_THICK)/2,FINGER_THICK/2,.009),
            (rear,tip,-(opening+FINGER_THICK)/2,FINGER_THICK/2,.009),
            (rear-PALM_DEPTH,rear,0.,.045,.0225),
            (rear-PALM_DEPTH-.038,rear-PALM_DEPTH,0.,.022,.017))

def _range_at_z(start,end,zlo,zhi,slope):
    # Reference height at translation t is Z - t*slope; t <= 0 is outside.
    tilted = slope>EPS
    den = np.where(tilted,slope,1.)
    lo = np.maximum(start,np.where(tilted,(Z-zhi)/den,-np.inf))
    hi = np.minimum(end,np.where(tilted,(Z-zlo)/den,np.inf))
    return lo,hi,(lo<=hi)&(tilted|((Z>=zlo)&(Z<=zhi)))

def _rect_overlap(ax,ay,c,s,half_u,half_v,b):
    dx,dy = b.x-ax,b.y-ay
    u,v = dx*c+dy*s, -dx*s+dy*c
    if b.kind=="cylinder":
        return np.maximum(abs(u)-half_u,0)**2+np.maximum(abs(v)-half_v,0)**2 < (b.hx-EPS)**2
    if b.yaw:
        cs,sn = b.axes()[0]
        dx,dy = dx*cs+dy*sn,dy*cs-dx*sn
        c,s = c*cs+s*sn,s*cs-c*sn
    ac,ass = abs(c),abs(s)
    return ((abs(u)<half_u+b.hx*ac+b.hy*ass-EPS)&
            (abs(v)<half_v+b.hx*ass+b.hy*ac-EPS)&
            (abs(dx)<b.hx+half_u*ac+half_v*ass-EPS)&
            (abs(dy)<b.hy+half_u*ass+half_v*ac-EPS))

def _prism_sweep(x,y,b,part,lift=0.,vertical=0.,travel=True):
    a,e,v,w,h = part
    start = -(x+.12)/COS if travel else 0.
    low,high,active = _range_at_z(start,0.,b.bottom-h-vertical-lift+EPS,
                                  b.bottom+b.h+h-lift-EPS,SLOPE)
    u = (low+high+a+e)/2
    return active & _rect_overlap(x+u*COS-v*SIN,y+u*SIN+v*COS,COS,SIN,
                                  (high-low+e-a)/2,w,b)

def _wall_bodies():
    return [Body("box",(a[0]+b[0])/2,(a[1]+b[1])/2,(b[0]-a[0])/2,
                 (b[1]-a[1])/2,b[2]-a[2],a[2]) for a,b in WALLS]

WALL_BODIES = _wall_bodies()

def _carry_hits(x,y,target,b):
    # Cylinder centre traverses a line segment. Clip first against vertical
    # overlap, then use disc vs segment (cylinder) or rounded rectangle (box).
    offset = target.center-np.array([x,y])
    low,high,active = _range_at_z(-(x+.12)/COS,0.,Z+b.bottom-target.h-LIFT+EPS,
                                  Z+b.bottom+b.h-LIFT-EPS,SLOPE)
    dx,dy = b.x-x-offset[0], b.y-y-offset[1]
    along = dx*COS+dy*SIN
    perp = dy*COS-dx*SIN
    if b.kind=="cylinder":
        return active & ((along-np.clip(along,low,high))**2+perp**2<(target.hx+b.hx-EPS)**2)
    # Minimum distance from a segment to an AABB: intersection, endpoints,
    # or perpendicular projection of a corner. All features are included.
    half = (high-low)/2
    mid = (high+low)/2
    cross = _rect_overlap(target.x+mid*COS,target.y+mid*SIN,COS,SIN,half,0.,b)
    c,s = COS,SIN
    if b.yaw:
        cs,sn = b.axes()[0]
        dx,dy = dx*cs+dy*sn,dy*cs-dx*sn
        c,s = c*cs+s*sn,s*cs-c*sn
    dist2 = np.full(COS.shape,np.inf)
    for t in (low,high):
        dist2 = np.minimum(dist2,np.maximum(abs(dx-t*c)-b.hx,0)**2+
                           np.maximum(abs(dy-t*s)-b.hy,0)**2)
    for hx in (-b.hx,b.hx):
        for hy in (-b.hy,b.hy):
            u = (dx+hx)*c+(dy+hy)*s
            v = (dy+hy)*c-(dx+hx)*s
            dist2 = np.minimum(dist2,(u-np.clip(u,low,high))**2+v*v)
    return active & (cross|(dist2<(target.hx-EPS)**2))

def wall_mask(x,y):
    return np.logical_or.reduce([_prism_sweep(x,y,w,p) for w in WALL_BODIES for p in parts()])

def collision_mask(scene,x,y):
    return _collisions(scene,x,y)[0]

def _collisions(scene,x,y):
    target = scene.target
    hit = np.zeros(len(GRASPS),bool)
    approach = hit.copy()
    # Centre mismatch makes the two final finger contacts asymmetric.
    shift = -(target.x-x)*SIN+(target.y-y)*COS
    closed = 2*target.hx
    for b in [*scene.clutter,*WALL_BODIES]:
        for i,(opened,clamped) in enumerate(zip(parts(),parts(closed))):
            a,e,v,w,h = clamped
            if i<2:
                v = v+shift
                clamped = (a,e,v,w,h)
            inbound = _prism_sweep(x,y,b,opened)
            approach |= inbound
            hit |= inbound
            if i<2:
                # Closing jaws continuously span both endpoint positions.
                lateral = opened[2]
                closing = (a,e,(lateral+v)/2,w+abs(lateral-v)/2,h)
                hit |= _prism_sweep(x,y,b,closing,travel=False)
            hit |= _prism_sweep(x,y,b,clamped,vertical=LIFT,travel=False)
            hit |= _prism_sweep(x,y,b,clamped,lift=LIFT)
        hit |= _carry_hits(x,y,target,b)
    return hit,approach

def feasible_corridors(scene,center=None):
    x,y = scene.target.center if center is None else center
    return _capture(scene,x,y) & ~collision_mask(scene,x,y)

def _capture(scene,x,y):
    b = scene.target
    dx,dy = b.x-x,b.y-y
    axial,lat = dx*COS+dy*SIN,-dx*SIN+dy*COS
    return ((~np.full(len(GRASPS),scene.retrieved or b.tipped or any(o.tipped for o in scene.clutter) or b.kind!="cylinder")) &
            (abs(lat)+b.hx<OPEN/2)&(axial<.006)&(axial>.006-FINGER_LENGTH+b.hx)&
            (Z>.009+b.bottom)&(Z<b.bottom+b.h-.009))

def grasp_result(scene,pose,config=SimConfig()):
    if not isinstance(pose,GraspPose) or not 0<=pose.index<len(GRASPS):
        raise ValueError("invalid grasp pose")
    if not _capture(scene,pose.x,pose.y)[pose.index]:
        return False,"outside_antipodal_capture",config.grasp_time,0.
    hit,inbound = _collisions(scene,pose.x,pose.y)
    if hit[pose.index]:
        # Small fixed-speed compliant stop, effective tool mass 0.65 kg.
        return False,("approach_collision" if inbound[pose.index] else "extraction_collision"),config.grasp_time,.5*.65*.12**2
    return True,"retrieved",config.grasp_time,0.

def execute_grasp(scene,grasp_pose,config=SimConfig()):
    result = grasp_result(scene,grasp_pose,config)
    if result[0]:
        scene.retrieved = True
    return result

def _clamp(b):
    hx,hy = b.half_bounds()
    b.x = float(np.clip(b.x,hx,HIGH[0]-hx))
    b.y = float(np.clip(b.y,LOW[1]+hy,HIGH[1]-hy))

def _advance(bodies,selected,step,angle=0.):
    """Sequential nonpenetration impulses with Coulomb support and hard walls."""
    initial = np.array([b.center for b in bodies])
    old_yaw = selected.yaw
    selected.yaw += angle
    selected.x += step[0]
    selected.y += step[1]
    _clamp(selected)
    for _ in range(24):
        max_depth = 0.
        for i,a in enumerate(bodies):
            for b in bodies[i+1:]:
                depth,n = contact(a,b)
                if depth<=2e-9:
                    continue
                max_depth = max(max_depth,depth)
                # Kinematic pusher retains its prescribed step. Other bodies
                # share the correction according to their relative floor mass.
                ma,mb = a.hx*a.hy*a.h,b.hx*b.hy*b.h
                share = 0 if a is selected else (1 if b is selected else mb/(ma+mb))
                da,db = -share*depth*n,(1-share)*depth*n
                a.x,a.y = a.x+da[0],a.y+da[1]
                b.x,b.y = b.x+db[0],b.y+db[1]
                _clamp(a)
                _clamp(b)
        if max_depth <= 2e-9:
            return True
    selected.yaw = old_yaw
    for b,xy in zip(bodies,initial):
        b.x,b.y = xy
    return False

def _push_access(bodies,selected,direction,z):
    """Straight ingress of a 6 mm vertical pin to the commanded contact face."""
    pin = .003
    if selected.kind=="cylinder":
        radius = selected.hx
    else:
        local = abs(selected.axes()@direction)
        radius = min(np.array([selected.hx,selected.hy])/np.maximum(local,1e-12))
    end = selected.center-direction*(radius+pin)
    if end[0]<-pin or abs(end[1])+pin>HIGH[1]:
        return False
    starts = np.column_stack((np.full(19,-.012),np.linspace(-.17,.17,19)))
    diff = end-starts
    length = np.linalg.norm(diff,axis=1)
    c,s = diff[:,0]/length,diff[:,1]/length
    mid = (starts+end)/2
    free = np.ones(len(starts),bool)
    for b in bodies:
        if b is selected or not b.bottom-.003 < z < b.bottom+b.h+.003:
            continue
        # Shaft has a rectangular horizontal section of width 2*pin.
        free &= ~_rect_overlap(mid[:,0],mid[:,1],c,s,length/2,pin,b)
    return bool(free.any())

def execute_clear(scene,target_pos_or_cluster,push_dir,config=SimConfig(),belief=None,
                  *,measure_gt=True):
    """A force-limited short stroke selected by a measured surface point.

    The optional oracle count is for offline diagnostics. Policy-facing callers
    disable it. All contact bodies stay upright until the stability threshold
    flags loss of support; a tipped target is terminal for this grasp model.
    """
    pos = np.asarray(target_pos_or_cluster,dtype=float).ravel()
    direction = np.asarray(push_dir,dtype=float).ravel()
    if len(pos)<2 or len(direction)<2 or not np.all(np.isfinite(np.r_[pos,direction])):
        raise ValueError("invalid push command")
    direction = direction[:2].copy()
    norm = np.linalg.norm(direction)
    if norm==0:
        raise ValueError("zero push direction")
    direction /= norm
    bodies = [scene.target,*scene.clutter]
    # Contact may be directed to the target by a bad segmentation.
    dist = [max(0.,np.linalg.norm(pos[:2]-b.center)-b.hx) if b.kind=="cylinder"
            else np.linalg.norm(np.maximum(abs(b.axes()@(pos[:2]-b.center))-[b.hx,b.hy],0.))
            for b in bodies]
    i = int(np.argmin(dist))
    if scene.retrieved or any(b.tipped for b in bodies) or dist[i]>.021 or (len(pos)>2 and not bodies[i].bottom-.012<=pos[2]<=bodies[i].bottom+bodies[i].h+.012):
        return 0,False,0,config.clear_time,0.
    before = feasible_corridors(scene) if measure_gt else None
    selected = bodies[i]
    z = pos[2] if len(pos)>2 else min(.025,selected.h/2)
    if not _push_access(bodies,selected,direction,z):
        return 0,False,0,config.clear_time,0.
    arm = pos[:2]-selected.center
    torque = arm[0]*direction[1]-arm[1]*direction[0]
    initial = np.array([b.center for b in bodies])
    # Fixed normal force, Coulomb friction and effective motor stiffness.
    mu = .34 if selected.kind=="box" else .27
    mass = selected.h*(4*selected.hx*selected.hy if selected.kind=="box"
                       else np.pi*selected.hx**2)*550.
    length = max(0.,config.push_distance-mu*mass*9.81/95.)
    steps = max(1,int(np.ceil(length/.003)))
    for _ in range(steps):
        angle = (np.clip(.18*torque*length/(selected.hx**2+selected.hy**2),-.35,.35)/steps
                 if selected.kind=="box" else 0.)
        if not _advance(bodies,selected,length*direction/steps,angle):
            break
    movement = np.array([np.linalg.norm(b.center-xy) for b,xy in zip(bodies,initial)])
    for j,b in enumerate(bodies):
        if movement[j]<=.002:
            continue
        motion = (b.center-initial[j])/movement[j]
        # A direct force acts at the pin height. Distributed side-wall
        # contact in a cascade acts no higher than the overlap midpoint.
        lever = max(0.,z-b.bottom)
        if j!=i:
            lever = min(lever,.5*min(selected.h,b.h))
        support = b.hx if b.kind=="cylinder" else abs(b.axes()@motion)@[b.hx,b.hy]
        friction = .34 if b.kind=="box" else .27
        if friction*lever>support:
            b.tipped = True
    lost_reach = bool(movement[0]>.0001 and not feasible_corridors(Scene(scene.target,[])).any())
    disturbed = bool(movement[0]>.003 or scene.target.tipped or lost_reach)
    displaced = int(np.count_nonzero(movement>.0001))
    if belief is not None:
        belief.invalidate_push(pos,direction,config.push_distance)
    newly = int(np.count_nonzero(feasible_corridors(scene)&~before)) if measure_gt else 0
    cost = float(movement.sum()/.05+disturbed+sum(b.tipped for b in bodies))
    if not valid(scene,tolerance=3e-9):
        raise ArithmeticError("contact solver left a penetration")
    return displaced,disturbed,newly,config.clear_time,cost

def unlocking_push(scene):
    """Offline witness search, at most two physically executed lateral strokes."""
    for i,body in enumerate(scene.clutter[:2]):
        sign = 1. if body.y>=scene.target.y else -1.
        trial = scene.copy()
        actions = []
        for _ in range(2):
            b = trial.clutter[i]
            cmd = ((b.x,b.y,.025),(0.,sign))
            changed,disturbed,_,_,_ = execute_clear(trial,*cmd,measure_gt=False)
            if not changed or disturbed:
                break
            actions.append(cmd)
            if feasible_corridors(trial).any():
                return actions
    return None
