import numpy as np

def manhattan_distance(x: list, y: list) -> float:
    out=0
    for i in range(len(x)):
        out+=abs(x[i]-y[i])
    return out