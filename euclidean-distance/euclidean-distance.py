import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    out=0
    for i in range(len(x)):
        out+=(x[i]-y[i])**2
    return np.sqrt(out)