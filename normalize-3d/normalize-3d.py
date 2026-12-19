import numpy as np

def normalize_3d(v: list) -> np.ndarray:
    nrm=0
    v=np.array(v)
    norms=np.sqrt(np.sum(v**2,axis=-1,keepdims=True))
    # Replace 0 norms with 1 so 0 / 1 safely evaluates to 0
    safe_norms = np.where(norms == 0, 1.0, norms)
    return v/safe_norms#this form is universal#