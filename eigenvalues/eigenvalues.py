import numpy as np


def _to_hessenberg(A: np.ndarray) -> np.ndarray:
    """Use Householder transformations to reduce a square matrix to a similar upper Hessenberg matrix."""
    H = A.copy()
    n = H.shape[0]
    for k in range(n - 2):
        x = H[k + 1:, k]
        norm_x = np.linalg.norm(x)
        if norm_x == 0.0:
            continue
        v = x.copy()
        v[0] += norm_x if x[0] >= 0 else -norm_x
        u = v / np.linalg.norm(v)
        H[k + 1:, k:] -= 2.0 * np.outer(u, u @ H[k + 1:, k:])
        H[:, k + 1:] -= 2.0 * np.outer(H[:, k + 1:] @ u, u)
        H[k + 2:, k] = 0.0
    return H


def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    A = np.array(matrix, dtype=float)
    n = A.shape[0]
    if n == 1:
        return np.array([A[0, 0]], dtype=float)

    eigenvalues = []
    blocks = [_to_hessenberg(A)]

    while blocks:
        M = blocks.pop()
        m = M.shape[0]

        if m == 1:
            eigenvalues.append(M[0, 0])
            continue

        if m == 2:
            a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
            tr = a + d
            disc = max(0.0, (a - d) ** 2 + 4.0 * b * c)
            s = np.sqrt(disc)
            eigenvalues.extend([0.5 * (tr + s), 0.5 * (tr - s)])
            continue

        converged = False
        for it in range(1000):
            # 1. Check the anti-diagonal for entries approaching zero; if any are found, perform a block decomposition to reduce the order of the system.
            split_idx = -1
            for i in range(m - 1, 0, -1):
                scale = abs(M[i - 1, i - 1]) + abs(M[i, i])
                if scale == 0.0:
                    scale = np.max(np.abs(M))
                if abs(M[i, i - 1]) <= 1e-12 * scale:
                    split_idx = i
                    break

            if split_idx != -1:
                blocks.append(M[:split_idx, :split_idx])
                blocks.append(M[split_idx:, split_idx:])
                converged = True
                break

            # 2. Shift selection: Defaults to the Wilkinson shift; uses an exceptional shift if convergence is not reached every 15 iterations.
            if it > 0 and it % 15 == 0:
                mu = (
                    M[m - 1, m - 1]
                    + 0.75 * abs(M[m - 1, m - 2])
                    + 0.4375 * abs(M[m - 2, m - 3])
                )
            else:
                a, b = M[m - 2, m - 2], M[m - 2, m - 1]
                c, d = M[m - 1, m - 2], M[m - 1, m - 1]
                tr = a + d
                disc = (a - d) ** 2 + 4.0 * b * c
                if disc >= 0.0:
                    s = np.sqrt(disc)
                    r1, r2 = 0.5 * (tr + s), 0.5 * (tr - s)
                    mu = r1 if abs(r1 - d) <= abs(r2 - d) else r2
                else:
                    mu = 0.5 * tr

            # 3. Perform a QR step with a shift, and clean up floating-point noise in the lower triangle.
            Q, R = np.linalg.qr(M - mu * np.eye(m))
            M = R @ Q + mu * np.eye(m)
            M = np.triu(M, -1)

        if not converged:
            eigenvalues.append(M[m - 1, m - 1])
            blocks.append(M[:m - 1, :m - 1])

    return np.sort(np.array(eigenvalues, dtype=float))