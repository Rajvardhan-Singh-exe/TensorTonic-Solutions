import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    anorm=0
    bnorm=0
    dp=0
    for i in range(len(a)):
        dp=dp+a[i]*b[i]
        anorm=anorm+a[i]**2
        bnorm=bnorm+b[i]**2
    anorm=anorm**0.5
    bnorm=bnorm**0.5
    if anorm ==0 or bnorm==0:
        return 0.0
    else:
        return dp/(anorm*bnorm)