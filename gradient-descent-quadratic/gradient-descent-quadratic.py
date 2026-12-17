def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    xn=x0
    for _ in range (steps):
        dx=2*a*xn+b
        xn=xn-lr*(dx)
    return xn