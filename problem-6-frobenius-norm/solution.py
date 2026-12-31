import numpy as np
from numpy.typing import ArrayLike


def solve(A: ArrayLike) -> float:
    """
    Compute the Frobenius norm of a matrix: the square root of the sum of the squares of all
    its entries.

    Returns:
        A float.
    """
    mat_A = np.asarray(A, dtype=float)
    return float(np.linalg.norm(mat_A, ord="fro"))
