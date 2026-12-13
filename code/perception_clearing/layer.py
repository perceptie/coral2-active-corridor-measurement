"""Simulator-side persistent semantic corruption."""
import numpy as np
from coral.config import TARGET, OBSTACLE
from coral.raycast_sensor import rays


def persistent(scene,depth,seg,pose,seed):
    # Simulator corruption only; fixed world target flank slab and matching obstacle-facing stripe.
    # The mask follows the physical object after a push, identically at every camera.
    pix=np.flatnonzero(np.isfinite(depth.ravel()) & (seg.ravel()>=OBSTACLE))
    points=np.asarray(pose.origin)+rays(pose)[pix]*depth.ravel()[pix,None]
    sign=1 if seed%2 else -1
    rel=points[:,:2]-scene.target.center
    z=points[:,2]
    tgt=seg.ravel()[pix]==TARGET
    corrupt=tgt & (rel[:,1]*sign>.006) & (z>.018) & (z<.115)
    corrupt|=(~tgt)&(rel[:,0]<0)&(abs(rel[:,1])<.042)&(abs(points[:,1]-scene.target.y)<.032)&(z>.027)&(z<.09)
    out=seg.copy()
    out.ravel()[pix[corrupt]]=OBSTACLE+TARGET-seg.ravel()[pix[corrupt]]
    return out
