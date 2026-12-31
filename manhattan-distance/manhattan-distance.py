import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    x=np.array(x)
    y=np.array(y)
    return np.sum(abs(x-y))