import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    return np.sum(abs(np.subtract(x,y)))#optimised further