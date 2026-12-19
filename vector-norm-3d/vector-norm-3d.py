import numpy as np

def vector_norm_3d(v: list) -> float | np.ndarray:
   v=np.asarray(v,dtype=float)
   return np.sqrt(np.einsum('...i,...i->...', v, v))