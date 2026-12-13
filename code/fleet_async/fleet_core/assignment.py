from pathlib import Path
import ctypes as C
import numpy as np
_lib=C.CDLL(str(Path(__file__).with_name('libassign.so')))
f=_lib.max_assign
f.argtypes=[C.c_int,C.c_int,np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')]
f.restype=None
def linear_sum_assignment(mat,maximize=True):
    n,m=mat.shape
    assert maximize and n<=m
    result=np.empty(n,np.int32)
    f(n,m,np.ascontiguousarray(mat,dtype=np.float64),result)
    return np.arange(n),result
