import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    m=np.asarray(matrix,dtype=float)
        
    if norm_type=="l1":
        p=1
        norm=((np.sum(np.abs(m)**p,axis=axis,keepdims=True))**(1/p))
        safe_norm=np.where(norm==0,1.0,norm)
        return m/safe_norm
    elif norm_type=="l2":
        p=2
        norm=((np.sum(np.abs(m)**p,axis=axis,keepdims=True))**(1/p))
        safe_norm=np.where(norm==0,1.0,norm)
        return m/safe_norm
    else:
        normmax=norm=np.max(np.abs(m),axis=axis,keepdims=True)
        safe_norm=np.where(normmax==0,1.0,normmax)
        return m/safe_norm