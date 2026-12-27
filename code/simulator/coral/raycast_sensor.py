"""Pinhole axial depth in metres. Rays have unit optical-axis component."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from .config import MISS, WALL, OBSTACLE, TARGET, SimConfig
from .scene_3d import WALLS, Scene

@dataclass(frozen=True)
class CameraPose:
    view: int
    origin: tuple
    look_at: tuple
    height: int
    width: int
    hfov: float

    @property
    @lru_cache(maxsize=256)
    def basis(self):
        forward = np.subtract(self.look_at,self.origin)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward,[0.,0.,1.])
        right /= np.linalg.norm(right)
        return right,np.cross(right,forward),forward

    @property
    def focal(self):
        return .5*self.width/_tan64(math.radians(self.hfov/2))

@lru_cache(maxsize=256)
def camera(view, height=48, width=64, hfov=57.):
    locations = ((-.28,0,.135),(-.32,.135,.098),(-.32,-.135,.098),
                 (-.25,.245,.135),(-.25,-.245,.135),(-.18,.30,.175),
                 (-.18,-.30,.175),(-.26,.14,.30),(-.26,-.14,.30),
                 (-.18,.28,.27),(-.18,-.28,.27),(-.30,0,.32),(-.38,0,.07))
    if not 0 <= view < len(locations):
        raise ValueError("invalid viewpoint")
    return CameraPose(view,locations[view],(.18,0.,.088),height,width,hfov)

@lru_cache(maxsize=256)
def rays(pose):
    right,up,forward = pose.basis
    v,u = np.indices((pose.height,pose.width))
    u = (u.ravel()+.5-pose.width/2)/pose.focal
    v = (pose.height/2-v.ravel()-.5)/pose.focal
    result = (forward+u[:,None]*right+v[:,None]*up).astype(np.float64)
    result.flags.writeable = False
    return result

def ray_aabb(origin, directions, lo, hi):
    origin = np.asarray(origin)
    ds = np.asarray(directions)
    near = np.full(ds.shape[:-1],-np.inf)
    far = np.full(ds.shape[:-1],np.inf)
    for axis in range(3):
        d = ds[...,axis]
        nonzero = abs(d)>1e-14
        inv = np.divide(1.,d,out=np.zeros_like(d,dtype=float),where=nonzero)
        a,b = (lo[axis]-origin[axis])*inv,(hi[axis]-origin[axis])*inv
        near = np.maximum(near,np.where(nonzero,np.minimum(a,b),-np.inf))
        inside = lo[axis]<=origin[axis]<=hi[axis]
        far = np.minimum(far,np.where(nonzero,np.maximum(a,b),np.inf if inside else -np.inf))
    hit = np.where(near>=0,near,far)
    return np.where((far>=near)&(hit>=0),hit,np.inf)

def ray_cylinder(origin,directions,center,radius,bottom,top):
    d = np.asarray(directions)
    ox,oy = np.subtract(origin[:2],center)
    a = d[...,0]**2+d[...,1]**2
    b = ox*d[...,0]+oy*d[...,1]
    c = ox*ox+oy*oy-radius**2
    disc = b*b-a*c
    root = np.sqrt(np.maximum(disc,0))
    den = np.where(a>1e-20,a,1.)
    t = np.full_like(a,np.inf,dtype=float)
    for q in ((-b-root)/den,(-b+root)/den):
        z = origin[2]+d[...,2]*q
        t = np.minimum(t,np.where((a>1e-20)&(disc>=0)&(q>=0)&(z>=bottom)&(z<=top),q,np.inf))
    dz = d[...,2]
    for cap in (bottom,top):
        q = (cap-origin[2])/np.where(abs(dz)>1e-14,dz,1.)
        inside = (ox+q*d[...,0])**2+(oy+q*d[...,1])**2 <= radius**2
        t = np.minimum(t,np.where((abs(dz)>1e-14)&(q>=0)&inside,q,np.inf))
    return t

@lru_cache(maxsize=256)
def wall_depth(pose):
    ds = rays(pose)
    return np.minimum.reduce([ray_aabb(pose.origin,ds,*w) for w in WALLS])

@lru_cache(maxsize=256)
def _ray_terms(pose):
    d = rays(pose).reshape(pose.height,pose.width,3)
    parallel = bool((abs(d)<1e-14).any())
    inv = np.divide(1.,d,out=np.zeros_like(d),where=abs(d)>1e-14)
    horizontal = d[...,0]**2+d[...,1]**2
    return inv,horizontal,1/np.maximum(horizontal,1e-20),parallel

def _body_depth(obj,pose,d,roi,terms):
    inv,a,inv_a,parallel = terms
    if obj.yaw and obj.kind=="box":
        axes = obj.axes()
        local = np.array(pose.origin)
        local[:2] = axes@(local[:2]-obj.center)
        directions = d.copy()
        directions[...,:2] = d[...,:2]@axes.T
        return ray_aabb(local,directions,(-obj.hx,-obj.hy,obj.bottom),
                        (obj.hx,obj.hy,obj.bottom+obj.h))
    if parallel:
        if obj.kind=="cylinder":
            return ray_cylinder(pose.origin,d,(obj.x,obj.y),obj.hx,obj.bottom,obj.bottom+obj.h)
        return ray_aabb(pose.origin,d,(obj.x-obj.hx,obj.y-obj.hy,obj.bottom),
                        (obj.x+obj.hx,obj.y+obj.hy,obj.bottom+obj.h))
    # Camera is in front of every supported shelf object. Positive entry to
    # the intersection of the horizontal footprint and z slab is the first hit.
    inv = inv[roi]
    ox,oy,oz = pose.origin
    cz = (obj.bottom+obj.h/2-oz)*inv[...,2]
    hz = .5*obj.h*abs(inv[...,2])
    if obj.kind=="cylinder":
        ox,oy = ox-obj.x,oy-obj.y
        b = ox*d[...,0]+oy*d[...,1]
        disc = b*b-a[roi]*(ox*ox+oy*oy-obj.hx**2)
        half = np.sqrt(np.maximum(disc,0))*inv_a[roi]
        mid = -b*inv_a[roi]
        near = np.maximum(mid-half,cz-hz)
        far = np.minimum(mid+half,cz+hz)
        return np.where((disc>=0)&(near<=far)&(near>=0),near,np.inf)
    cx,cy = (obj.x-ox)*inv[...,0],(obj.y-oy)*inv[...,1]
    hx,hy = obj.hx*abs(inv[...,0]),obj.hy*abs(inv[...,1])
    near = np.maximum(np.maximum(cx-hx,cy-hy),cz-hz)
    far = np.minimum(np.minimum(cx+hx,cy+hy),cz+hz)
    return np.where((near<=far)&(near>=0),near,np.inf)

def render(scene, view, config=SimConfig(), rng=None):
    pose = camera(view,config.height,config.width,config.hfov)
    ds = rays(pose)
    depth = wall_depth(pose).copy()
    mask = np.where(np.isfinite(depth),WALL,MISS).astype(np.uint8)
    bodies = [(b,OBSTACLE) for b in scene.clutter]
    if not scene.retrieved:
        bodies.append((scene.target,TARGET))
    shape = (pose.height,pose.width)
    depth,mask = depth.reshape(shape),mask.reshape(shape)
    field = ds.reshape(*shape,3)
    terms = _ray_terms(pose)
    basis = np.asarray(pose.basis)
    for obj,label in bodies:
        # Conservative projected AABB: trace only pixels whose ray might
        # intersect this body. Final depth still uses the analytic surface.
        hx,hy = obj.half_bounds()
        u,v,z = basis@np.subtract((obj.x,obj.y,obj.bottom+obj.h/2),pose.origin)
        du,dv,dz = abs(basis)@(hx,hy,obj.h/2)
        if z-dz>0:
            z0,z1 = z-dz,z+dz
            col0 = int(np.floor(pose.width/2+pose.focal*min((u-du)/z0,(u-du)/z1)))
            col1 = int(np.ceil(pose.width/2+pose.focal*max((u+du)/z0,(u+du)/z1)))
            row0 = int(np.floor(pose.height/2-pose.focal*max((v+dv)/z0,(v+dv)/z1)))
            row1 = int(np.ceil(pose.height/2-pose.focal*min((v-dv)/z0,(v-dv)/z1)))
            roi = np.s_[max(0,row0):max(0,min(pose.height,row1)),max(0,col0):max(0,min(pose.width,col1))]
        else:
            roi = np.s_[:,:]
        ds = field[roi]
        if not ds.size:
            continue
        dist = _body_depth(obj,pose,ds,roi,terms)
        current,ids = depth[roi],mask[roi]
        closer = dist<current
        current[closer],ids[closer] = dist[closer],label
    depth = depth.reshape(pose.height,pose.width)
    mask = mask.reshape(depth.shape)
    if config.noise_scale or config.seg_noise:
        rng = np.random.default_rng() if rng is None else rng
        valid = np.isfinite(depth)
        if config.noise_scale:
            # Range/semantic discontinuities include same-labelled occluding edges.
            edge = np.zeros_like(valid)
            safe = np.where(valid,depth,0.)
            for axis in range(2):
                a,b = [slice(None)]*2,[slice(None)]*2
                a[axis],b[axis] = slice(None,-1),slice(1,None)
                left,right = tuple(a),tuple(b)
                jump = abs(safe[left]-safe[right])
                # Pixel footprint z/f and axial gradient approximate incidence
                # on a local tangent plane. tan(75 degrees) = 3.732.
                grazing = jump > (3.732/pose.focal)*np.minimum(safe[left],safe[right])
                boundary = grazing|(jump>.018)|(mask[left]!=mask[right])
                edge[left] |= boundary
                edge[right] |= boundary
            z = depth[valid]
            depth[valid] += rng.standard_normal(z.shape)*((.004*z*z+.0015)*config.noise_scale)
            drop = edge & (rng.random(depth.shape)<min(1.,.03*config.noise_scale))
            depth[drop], mask[drop] = np.inf,MISS
        if config.seg_noise:
            flip = (mask>=OBSTACLE)&(rng.random(depth.shape)<config.seg_noise)
            mask[flip] = OBSTACLE+TARGET-mask[flip]
    return depth.astype(np.float32),mask,pose

def frontal_visibility(scene,cfg=SimConfig(noise_scale=0)):
    """Simulator-side diagnostic: visible target pixels / isolated target pixels."""
    full = render(scene,0,cfg)[1]
    isolated = render(Scene(scene.target,[]),0,cfg)[1]
    return np.count_nonzero(full==TARGET)/max(1,np.count_nonzero(isolated==TARGET))

@lru_cache(maxsize=256)
def _tan64(value):
    from decimal import Decimal,localcontext
    with localcontext() as context:
        context.prec=80
        x=Decimal.from_float(value)
        s=a=x
        c=b=Decimal(1)
        for i in range(1,36):
            a*=-x*x/(2*i*(2*i+1))
            b*=-x*x/((2*i-1)*2*i)
            s+=a
            c+=b
        return float(s/c)
