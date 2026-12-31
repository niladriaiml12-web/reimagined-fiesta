import numpy as np
from numpy.typing import ArrayLike


def solve(a: ArrayLike, b: ArrayLike) -> float:
    """
    Compute the cosine of the angle between two equal-length vectors.

    Returns:
        A float in [-1, 1]. If either vector is all zeros the angle
        is undefined and the function returns `0.0`.
    """
    vec_a = np.asarray(a, dtype=float)
    vec_b = np.asarray(b, dtype=float)

    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    similarity = np.dot(vec_a, vec_b) / (norm_a * norm_b)
    return float(np.clip(similarity, -1.0, 1.0))
