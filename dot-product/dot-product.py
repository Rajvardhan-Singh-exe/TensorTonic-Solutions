import numpy as np

def dot_product(x: list, y: list) -> float:
   dp=0
   for i in range(len(x)):
       dp=dp+x[i]*y[i]
   return dp