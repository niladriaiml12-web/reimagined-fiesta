import numpy as np
from numpy.typing import ArrayLike


def make_tensor(data: ArrayLike, dtype: np.dtype | None = None) -> np.ndarray:
    """
    Mirrors torch.tensor(data, dtype=dtype)'s dtype-inference rule, which differs from NumPy's own default:
    - if dtype is given, cast to it, no inference needed.
    - otherwise, if the inferred dtype is floating-point, use float32 (PyTorch's real default float dtype), NOT NumPy's own default of float64.
    - otherwise (integers, bools), keep whatever NumPy inferred.
    """
    if dtype is not None:
        return np.array(data, dtype=dtype)
    arr = np.array(data)
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32)
    return arr


def zeros(shape: tuple[int, ...], dtype: np.dtype = np.float32) -> np.ndarray:
    """Mirrors torch.zeros(shape, dtype=dtype) -- PyTorch's own default dtype is float32."""
    return np.zeros(shape, dtype=dtype)


def ones(shape: tuple[int, ...], dtype: np.dtype = np.float32) -> np.ndarray:
    """Mirrors torch.ones(shape, dtype=dtype)."""
    return np.ones(shape, dtype=dtype)


def arange(start: float, stop: float, step: float = 1, dtype: np.dtype | None = None) -> np.ndarray:
    """Mirrors torch.arange(start, stop, step, dtype=dtype), same float32-default rule as make_tensor."""
    if dtype is not None:
        return np.arange(start, stop, step, dtype=dtype)
    arr = np.arange(start, stop, step)
    if np.issubdtype(arr.dtype, np.floating):
        return arr.astype(np.float32)
    return arr
