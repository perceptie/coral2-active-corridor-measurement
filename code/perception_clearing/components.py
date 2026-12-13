import numpy as np
from itertools import product
OFFSETS=[o for o in product((-1,0,1),repeat=3) if any(o)]
def components(grid,dims):
    # Pad once, then flood only occupied lattice sites.
    shape=np.array(dims)+2
    keys=np.ravel_multi_index((grid+1).T,shape)
    todo=set(keys.tolist())
    labels={}
    strides=np.array([shape[1]*shape[2],shape[2],1])
    offsets=(np.asarray(OFFSETS)@strides).tolist()
    i=0
    while todo:
        i+=1
        queue=[todo.pop()]
        while queue:
            q=queue.pop()
            labels[q]=i
            for offset in offsets:
                n=q+offset
                if n in todo:
                    todo.remove(n)
                    queue.append(n)
    return np.fromiter((labels[q] for q in keys),int,count=len(keys))
