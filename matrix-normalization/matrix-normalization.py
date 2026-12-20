import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -> np.ndarray:
    m = np.asarray(matrix, dtype=float)

    if norm_type == "l2":
        norm = np.sqrt((m * m).sum(axis=axis, keepdims=True))
    elif norm_type == "l1":
        norm = np.abs(m).sum(axis=axis, keepdims=True)
    elif norm_type == "max":
        norm = np.abs(m).max(axis=axis, keepdims=True)
    else:
        raise ValueError(f"Invalid norm_type: {norm_type!r}. Expected 'l1', 'l2', or 'max'.")

    norm[norm == 0] = 1.0
    return m / norm
