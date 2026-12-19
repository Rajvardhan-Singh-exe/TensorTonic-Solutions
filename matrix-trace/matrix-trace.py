import numpy as np

def matrix_trace(A: list) -> float:
    trace=0
    for i in range(len(A)):
        trace=trace+A[i][i]
    return trace