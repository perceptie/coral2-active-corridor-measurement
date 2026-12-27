"""Observation-only occupancy mapping and discrete swept-volume reasoning."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from .config import (LOW,HIGH,CELL,SHAPE,GRASPS,MISS,WALL,OBSTACLE,TARGET,SimConfig)
from .raycast_sensor import camera,rays,wall_depth
from .physics_push_grasp import GraspPose,COS,SIN,SLOPE,Z,parts,wall_mask

N = int(np.prod(SHAPE))
K = len(GRASPS)
LOG_LEVELS = np.arange(-120,81,dtype=np.float32)/10
LOG_FREE = (-np.logaddexp(0.,LOG_LEVELS.astype(np.float64))).astype(np.float32)
PROB = 1/(1+np.exp(-LOG_LEVELS.astype(np.float64)))
ENTROPY = (-(PROB*np.log2(PROB)+(1-PROB)*np.log2(1-PROB))).astype(np.float32)
XYZ = LOW+(np.indices(SHAPE).reshape(3,-1).T+.5)*CELL

@lru_cache(maxsize=256)
def traversal(pose):
    """Parallel Siddon traversal: all x/y/z grid-plane crossings sorted per ray."""
    origin = np.array(pose.origin)
    directions = rays(pose)
    chunks = []
    for j,n in enumerate(SHAPE):
        planes = LOW[j]+np.arange(n+1)*CELL
        ds = directions[:,j,None]
        chunks.append(np.divide(planes-origin[j],ds,out=np.full((len(ds),len(planes)),np.inf),
                                where=abs(ds)>1e-14))
    cuts = np.sort(np.column_stack(chunks),axis=1)
    valid = (cuts[:,:-1]>=0)&np.isfinite(cuts[:,1:])&(cuts[:,1:]>cuts[:,:-1]+1e-10)
    pixels,idx = np.nonzero(valid)
    near,far = cuts[pixels,idx],cuts[pixels,idx+1]
    point = origin+.5*(near+far)[:,None]*directions[pixels]
    ijk = np.floor((point-LOW)/CELL).astype(int)
    keep = ((ijk>=0)&(ijk<SHAPE)).all(axis=1)
    return (pixels[keep].astype(np.intp),
            np.ravel_multi_index(ijk[keep].T,SHAPE).astype(np.intp),
            far[keep].astype(np.float32))

@lru_cache(maxsize=256)
def wall_cells(pose):
    # Boundary observations have their own one-cell exterior shell. The
    # interior still has exactly 24 x 24 x 18 cells available for occupancy.
    depth = wall_depth(pose)
    valid = np.isfinite(depth)
    p = np.array(pose.origin)+rays(pose)*np.where(valid,depth,0.)[:,None]
    grid = np.floor((p-LOW)/CELL).astype(int)+1
    shape = np.array(SHAPE)+2
    grid = np.clip(grid,0,shape-1)
    distances = np.column_stack((abs(p[:,0]-HIGH[0]),abs(p[:,1]-LOW[1]),
                                 abs(p[:,1]-HIGH[1]),abs(p[:,2]-LOW[2]),abs(p[:,2]-HIGH[2])))
    face = distances.argmin(1)
    for i,(axis,edge) in enumerate(((0,-1),(1,0),(1,-1),(2,0),(2,-1))):
        grid[face==i,axis] = shape[axis]-1 if edge<0 else 0
    return np.ravel_multi_index(grid.T,shape)

@lru_cache(maxsize=256)
def projection(pose):
    """Voxel-centre visibility z-buffer for scoring hypothetical views."""
    right,up,fw = pose.basis
    delta = XYZ-pose.origin
    def dot3(axis):
        # Pixel ownership changes at integer boundaries. Separate products and sums.
        products = delta * axis
        return (products[:, 0] + products[:, 1]) + products[:, 2]
    z = dot3(fw)
    col = np.floor(pose.width/2+dot3(right)*pose.focal/z).astype(int)
    row = np.floor(pose.height/2-dot3(up)*pose.focal/z).astype(int)
    inside = (col>=0)&(col<pose.width)&(row>=0)&(row<pose.height)&(z>0)
    # A ray to a voxel must enter the open face before touching a side or roof.
    t = -pose.origin[0]/delta[:,0]
    entry = np.array(pose.origin)+t[:,None]*delta
    inside &= (abs(entry[:,1])<=HIGH[1])&(entry[:,2]>=0)&(entry[:,2]<=HIGH[2])
    ids = np.clip(row,0,pose.height-1)*pose.width+np.clip(col,0,pose.width-1)
    return ids.astype(np.int32),z.astype(np.float32),inside

@lru_cache(maxsize=8)
def _visibility_graph(height,width,hfov):
    """For each occupied cell, (view, voxel) pairs behind it on the same ray.

    A sparse, calibrated shadow lookup implements exactly the same voxel-centre
    z-buffer as a per-view minimum-depth reduction.
    """
    inside = np.zeros((13,N),bool)
    sources,targets = [],[]
    for view in range(13):
        pix,z,inside[view] = projection(camera(view,height,width,hfov))
        ids = np.flatnonzero(inside[view])
        order = ids[np.lexsort((z[ids],pix[ids]))]
        largest = np.bincount(pix[ids]).max()
        for offset in range(1,largest):
            near,far = order[:-offset],order[offset:]
            keep = (pix[near]==pix[far]) & (z[far]>z[near]+.001)
            sources.append(near[keep])
            targets.append(far[keep]+view*N)
    src,dst = np.concatenate(sources),np.concatenate(targets)
    order = np.argsort(src,kind="stable")
    src,dst = src[order],dst[order]
    counts = np.bincount(src,minlength=N)
    starts = np.cumsum(counts)-counts
    table = np.full((N,counts.max()),13*N,np.int32)
    table[src,np.arange(len(src))-starts[src]] = dst
    return inside,table

@lru_cache(maxsize=128)
def _template(fx,fy):
    """Sparse swept-tool centre samples for each subvoxel translation phase."""
    grid = np.indices((29,49,SHAPE[2])).reshape(3,-1).T
    grid[:,:2] -= (27,24)
    local = (grid+.5)*CELL
    local[:,:2] -= (fx*CELL/8,fy*CELL/8)
    rows = []
    for i in range(K):
        u = local[:,0]*COS[i]+local[:,1]*SIN[i]
        v = -local[:,0]*SIN[i]+local[:,1]*COS[i]
        z = local[:,2]
        mask = np.zeros(len(u),bool)
        for a,e,off,w,h in parts():
            off = np.broadcast_to(off,(K,))[i]
            lo = u-e
            hi = np.minimum(0.,u-a)
            mask |= ((abs(v-off)<=w)&(lo<=hi)&
                     (z>=Z[i]-hi*SLOPE[i]-h)&(z<=Z[i]-lo*SLOPE[i]+h))
        rows.append(grid[mask].astype(np.int16))
    return rows

@lru_cache(maxsize=1024)
def _geometry(qx,qy):
    ix,fx = divmod(qx,8)
    iy,fy = divmod(qy,8)
    rows = []
    for offsets in _template(fx,fy):
        g = offsets+(ix,iy,0)
        g = g[((g[:,0]>=0)&(g[:,0]<SHAPE[0])&(g[:,1]>=0)&(g[:,1]<SHAPE[1]))]
        rows.append(np.ravel_multi_index(g.T,SHAPE).astype(np.int32))
    counts = np.array([len(r) for r in rows])
    starts = np.r_[0,np.cumsum(counts[:-1])]
    anchor = LOW[:2]+np.array([qx,qy])*CELL/8
    unique,inverse = np.unique(np.concatenate(rows),return_inverse=True)
    return rows,unique.astype(np.intp),inverse.ravel(),starts,counts,~wall_mask(*anchor)

@dataclass
class Evaluation:
    cert: np.ndarray
    amb: np.ndarray
    blk: np.ndarray
    valid: np.ndarray
    unknown: np.ndarray
    occupied: np.ndarray
    survival: np.ndarray

    @property
    def closed(self):
        return bool(self.valid.any() and not (self.cert|self.amb).any())

    @property
    def max_survival(self):
        return float(self.survival.max())

class CorridorBelief:
    def __init__(self,config=SimConfig()):
        self.cfg = config
        self.exact = config.noise_scale==0 and config.seg_noise==0
        self.log_odds = np.zeros(N,np.float32)
        self.labels = np.zeros(N,np.uint8)
        self.free = np.zeros(N,bool)
        self.wall_shell = np.zeros(tuple(np.array(SHAPE)+2),np.uint8)
        self.scores = np.zeros((3,N),np.float32)
        self._lattice = all(np.isclose(10*x,round(10*x),rtol=0.,atol=1e-8) for x in
                            (config.hit_log_likelihood_ratio,config.free_log_likelihood_ratio))
        self.visited = set()
        self.center = None
        self.family_version = 0
        self.radius = .032
        self.height = .11
        self._points = []
        self._eval = self._gains = self._attribution = None
        self._kin = np.zeros(K,bool)
        self._witness = np.zeros((K,N),bool) if self.exact else None
        self._unanchored_hits = []

    def _mark_witnesses(self,pts,vox):
        # A depth return may lie at the far corner of a 15 mm cell, outside
        # the tool that contains the cell centre. Only a metric surface point
        # strictly inside the continuous sweep can falsify an exact corridor.
        if self.center is None:
            if len(pts):
                self._unanchored_hits.append((pts,vox))
            return
        if self._unanchored_hits:
            previous = self._unanchored_hits+[(pts,vox)]
            pts,vox = (np.concatenate(items) for items in zip(*previous))
            self._unanchored_hits.clear()
        if not len(pts):
            return
        dx,dy = (pts[:,:2]-self.center).T
        u = COS[:,None]*dx+SIN[:,None]*dy
        v = -SIN[:,None]*dx+COS[:,None]*dy
        z = pts[:,2]-Z[:,None]
        hit = np.zeros(u.shape,bool)
        for a,e,off,w,h in parts():
            off = np.broadcast_to(off,(K,))[:,None]
            lo = u-e
            hi = np.minimum(0.,u-a)
            hit |= ((abs(v-off)<w-1e-7)&(lo<hi)&
                    (z>-hi*SLOPE[:,None]-h+1e-7)&(z<-lo*SLOPE[:,None]+h-1e-7))
        row,pixel = np.nonzero(hit)
        self._witness[row,vox[pixel]] = True

    def fork(self):
        import copy
        return copy.deepcopy(self)

    def _fit_target(self,pts):
        if not len(pts) or (self.exact and self.center is not None):
            return
        self._points.append(pts[::max(1,(len(pts)+95)//96)])
        pts = np.concatenate(self._points)
        k = int(.97*(len(pts)-1))
        h = np.partition(pts[:,2],k)[k]
        sides = pts[pts[:,2]<h-.004,:2]
        if len(sides)<3:
            sides = pts[:,:2]
        xy = sides.mean(axis=0)
        d = sides-xy
        # Centring makes the intercept orthogonal to both coordinates. The
        # 2 x 2 normal equations exactly eliminate it from the circle fit.
        squared = np.einsum("ij,ij->i",d,d)
        gram = d.T@d
        det = gram[0,0]*gram[1,1]-gram[0,1]**2
        radius = 0.
        if det>1e-10*gram.trace()**2:
            rhs = .5*(d.T@squared)
            shift = np.array([gram[1,1]*rhs[0]-gram[0,1]*rhs[1],
                              gram[0,0]*rhs[1]-gram[0,1]*rhs[0]])/det
            radius = np.sqrt(max(0.,squared.mean()+shift@shift))
        if .026<=radius<=.039:
            center = xy+shift
        else:
            # Fit a known-size cylinder to segmented returns when only a sliver
            # of the flank is visible. Frontal/previous pose seeds the fit.
            radius = self.radius
            center = xy+[radius,0.] if self.center is None else self.center.copy()
            for _ in range(6):
                d = center-sides
                lengths = np.maximum(np.linalg.norm(d,axis=1),1e-8)
                jac = d/lengths[:,None]
                step = np.linalg.solve(jac.T@jac+.1*np.eye(2),jac.T@(lengths-radius))
                center -= np.clip(step,-.008,.008)
                if np.max(abs(step))<.00005:
                    break
        self.radius,self.height = float(radius),float(h)
        # Limit the phase quantization error to 0.94 mm per axis.
        center = np.clip(center,LOW[:2]+radius,HIGH[:2]-radius)
        q = np.rint((center-LOW[:2])*8/CELL).astype(int)
        anchor = LOW[:2]+q*CELL/8
        if self.center is None or not np.array_equal(self.center,anchor):
            self.center = center if self.exact else anchor
            self.family_version += 1
            (self._rows,self._unique,self._inverse,self._starts,self._counts,self._kin) = _geometry(*q)
            if self.exact:
                self._kin = ~wall_mask(*center)

    def update(self,depth,seg,pose):
        depth = np.asarray(depth)
        seg = np.asarray(seg)
        if depth.shape!=(pose.height,pose.width) or seg.shape!=depth.shape:
            raise ValueError("depth and segmentation must match camera intrinsics")
        depth,seg = depth.ravel(),seg.ravel()
        valid = np.isfinite(depth)&(depth>0)&(seg!=MISS)
        pixels,vox,exit_dist = traversal(pose)
        margin = .00025 + self.cfg.noise_scale*(.0015+.004*np.where(valid,depth,0.)**2)
        limit = np.where(valid,depth-margin,-np.inf)
        free = np.zeros(N,bool)
        free[vox[exit_dist<limit[pixels]]] = True
        wall = valid & (seg==WALL)
        self.wall_shell.ravel()[wall_cells(pose)[wall]] = WALL
        hit_pixels = np.flatnonzero(valid & (seg>=OBSTACLE))
        pts = np.array(pose.origin)+rays(pose)[hit_pixels]*depth[hit_pixels,None]
        labels = seg[hit_pixels]
        self._fit_target(pts[labels==TARGET])
        grid = np.floor((pts-LOW)/CELL).astype(int)
        inside = ((grid>=0)&(grid<SHAPE)).all(axis=1)
        # Shelf boundaries lie exactly on grid planes. Their physical walls
        # are represented analytically; roundoff must not occupy an inner cell.
        inside &= labels!=WALL
        vox = np.ravel_multi_index(grid[inside].T,SHAPE)
        labels = labels[inside]
        free[vox] = False
        np.add(self.log_odds,self.cfg.free_log_likelihood_ratio,out=self.log_odds,where=free)
        obs,tgt = vox[labels==OBSTACLE],vox[labels==TARGET]
        # Buffered advanced-index assignment gives a single vote per frame
        # even when many adjacent pixels return from the same surface cell.
        self.scores[OBSTACLE-1,obs] = self.scores[OBSTACLE-1,obs]+1.
        self.scores[TARGET-1,tgt] = self.scores[TARGET-1,tgt]+1.
        self.log_odds[vox] = self.log_odds[vox]+self.cfg.hit_log_likelihood_ratio
        np.clip(self.log_odds,-12.,8.,out=self.log_odds)
        if self.exact:
            self._mark_witnesses(pts[inside][labels==OBSTACLE],obs)
            self.free |= free
            self.labels[tgt[self.labels[tgt]!=OBSTACLE]] = TARGET
            self.labels[obs] = OBSTACLE
            self.free[self.labels!=MISS] = False
        else:
            occ = self.log_odds>=self.cfg.block_threshold
            self.free[:] = self.log_odds<=self.cfg.free_threshold
            self.labels.fill(MISS)
            self.labels[occ] = np.where(self.scores[OBSTACLE-1,occ]>=self.scores[TARGET-1,occ],
                                        OBSTACLE,TARGET)
        self.visited.add(pose.view)
        self._eval = self._gains = self._attribution = None

    @property
    def unknown(self):
        return ~(self.free|(self.labels!=MISS))

    def pose(self,index):
        if self.center is None:
            raise ValueError("no localized target")
        return GraspPose(*self.center,int(index))

    def evaluation(self):
        if self._eval is not None:
            return self._eval
        valid = self._kin.copy()
        if self.center is None:
            # Before localization the family is unresolved, and cannot close.
            amb = np.ones(K,bool)
            self._eval = Evaluation(~amb,amb,~amb,valid,np.ones(K,int),np.zeros(K,int),amb*.5)
            return self._eval
        labels = self.labels[self._unique]
        local_free = self.free[self._unique]
        # Every row contains fewer than 65536 cells. Two integer histograms
        # share a single gather/reduction over compressed local voxel indices.
        codes = ((labels==OBSTACLE).astype(np.int32)<<16) | ((labels==MISS)&~local_free)
        totals = np.add.reduceat(codes[self._inverse],self._starts,dtype=np.int32)
        occupied,unknown = totals>>16,totals&65535
        if self.exact:
            witnessed = self._witness[:,self.labels==OBSTACLE].sum(axis=1,dtype=np.int32)
            unknown += np.where(witnessed==0,occupied,0)
            occupied = witnessed
        blk = valid&(occupied>0)
        cert = valid&(occupied==0)&(unknown==0)
        # Independent-cell posterior survival. Approximation and risk budget
        # apply to the discrete swept cells; execution still checks continuous geometry.
        if self.exact:
            survival = np.where(valid&~blk,np.exp2(-unknown.astype(float)),0.)
        else:
            local_odds = self.log_odds[self._unique]
            if self._lattice:
                levels = np.rint(10*local_odds+120).astype(np.intp)
                empty_log = LOG_FREE[levels]
            else:
                empty_log = -np.logaddexp(0.,local_odds)
            empty_log[labels==TARGET] = 0.
            log_survival = np.add.reduceat(empty_log[self._inverse],self._starts,dtype=np.float32)
            survival = np.array([_survival(float(x)) for x in log_survival])*valid
            cert &= survival>=1-self.cfg.collision_risk_limit
        amb = valid&~(cert|blk)
        self._eval = Evaluation(cert,amb,blk,valid,unknown,occupied,survival)
        return self._eval

    def view_gains(self):
        """Columns are CDG, uniform volumetric IG, and target-surface gain."""
        if self._gains is not None:
            return self._gains
        e = self.evaluation()
        unknown = self.unknown
        if self.exact:
            entropy = np.ones(N,np.float32)
        elif self._lattice:
            entropy = ENTROPY[np.rint(10*self.log_odds+120).astype(np.intp)]
        else:
            p = 1/(1+np.exp(-self.log_odds))
            entropy = -(p*np.log2(p)+(1-p)*np.log2(1-p))
        weights = np.zeros(N,np.float32)
        if self.center is not None:
            ids = np.flatnonzero(e.amb)
            priors = np.exp(-e.unknown[ids]/np.maximum(1,self._counts[ids]))
            for i,w in zip(ids,priors/max(priors.sum(),1e-12)):
                weights[self._rows[i]] += w
            centres = XYZ.reshape(*SHAPE,3)
            radial = np.hypot(centres[:,0,0,0,None]-self.center[0],
                              centres[None,0,:,0,1]-self.center[1])
            shell = ((abs(radial-self.radius)<CELL)[:,:,None] &
                     (centres[0,0,:,2]<=self.height+CELL)).ravel()
        else:
            shell = np.ones(N,bool)
        inside,shadows = _visibility_graph(self.cfg.height,self.cfg.width,self.cfg.hfov)
        visible = np.empty(13*N+1,bool)
        views = visible[:-1].reshape(13,N)
        np.logical_and(inside,unknown,out=views)
        visible[shadows[self.labels!=MISS]] = False
        utility = np.column_stack((weights*entropy,entropy,shell*entropy))
        table = np.einsum("ik,kj->ij",views,utility,dtype=np.float64,optimize=False).astype(np.float32)
        table[list(self.visited)] = -np.inf
        self._gains = table
        return table

    def blocker_attribution(self):
        if self._attribution is not None:
            return self._attribution
        e = self.evaluation()
        cells = set(np.flatnonzero(self.labels==OBSTACLE).tolist())
        components = []
        cid = np.full(N,-1,int)
        while cells:
            todo = [cells.pop()]
            group = []
            while todo:
                k = todo.pop()
                group.append(k)
                x,y,z = np.unravel_index(k,SHAPE)
                for axis,(n,stride) in enumerate(zip(SHAPE,(SHAPE[1]*SHAPE[2],SHAPE[2],1))):
                    c = (x,y,z)[axis]
                    for ok,next_k in ((c>0,k-stride),(c+1<n,k+stride)):
                        if ok and next_k in cells:
                            cells.remove(next_k)
                            todo.append(next_k)
            cid[group] = len(components)
            components.append(np.array(group,int))
        hitsets = {}
        for i in np.flatnonzero(e.blk):
            cells = np.flatnonzero(self._witness[i]) if self.exact else self._rows[i]
            ids = frozenset(int(j) for j in cid[cells] if j>=0)
            if ids:
                hitsets.setdefault(ids,[]).append(i)
        if not hitsets:
            return None
        size = min(map(len,hitsets))
        choices = [s for s in hitsets if len(s)==size]
        chosen = max(choices,key=lambda s:(len(hitsets[s]),-min(s)))
        # Among minimum-cardinality sets, equal sets are exactly the rows
        # unlocked by removing that set. Score the first executable stroke
        # by moving the observed cluster through the finite lateral actions.
        best = None
        for j in sorted(chosen):
            group = components[j]
            pts = XYZ[group]
            centroid = pts.mean(0)
            for dx,dy in ((0,1),(0,-1),(.4,.92),(.4,-.92)):
                direction = np.array([dx,dy],float)
                direction /= np.linalg.norm(direction)
                moved = pts.copy()
                moved[:,:2] += direction*self.cfg.push_distance
                g = np.floor((moved-LOW)/CELL).astype(int)
                inside = ((g>=0)&(g<SHAPE)).all(1)
                projected = np.ravel_multi_index(np.clip(g,0,np.array(SHAPE)-1).T,SHAPE)
                other = (cid[projected]>=0)&(cid[projected]!=j)
                removable = sum(not np.intersect1d(projected,self._rows[i]).size for i in hitsets[chosen])
                score = removable-2*other.mean()-3*(1-inside.mean())
                if best is None or score>best[0]:
                    best = score,centroid,direction
        self._attribution = dict(centroid=best[1],direction=best[2],minimum_set=tuple(sorted(chosen)),
            unlockable_corridors=len(hitsets[chosen]),single_push_count=len(hitsets[chosen]) if size==1 else 0,
            blocking_clusters={int(i):tuple(sorted(s)) for s,ids in hitsets.items() for i in ids})
        return self._attribution

    def invalidate_push(self,position,direction,distance):
        # All tabletop objects are floor supported. Unknown chains can transmit
        # contact in any direction. Reset the entire possible disturbance slab,
        # independently of the privileged list of bodies that actually moved.
        changed = XYZ[:,2]<=.21+CELL
        self.log_odds[changed] = 0
        self.labels[changed] = MISS
        self.free[changed] = False
        self.scores[:,changed] = 0
        if self.exact:
            self._witness.fill(False)
            self._unanchored_hits.clear()
        self._points.clear()
        self.center = None
        self._kin = np.zeros(K,bool)
        self.visited.clear()
        self._eval = self._gains = self._attribution = None

@lru_cache(maxsize=65536)
def _survival(x):
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 55
        return float(Decimal.from_float(x).exp())
