import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
   A=np.array(A)
   i,j=np.shape(A)
   out=np.zeros((j,i))
   for _ in range(i):
        for t in range(j):
            out[t][_]=A[_][t] 
   return out
