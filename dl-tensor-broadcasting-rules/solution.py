from itertools import zip_longest


def broadcast_shapes(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...] | None:
    """
    Mirrors NumPy/PyTorch's broadcasting rule for determining the
    result shape of an elementwise operation between two arrays.

    Returns:
        the broadcast result shape, or None if the two shapes are
        incompatible.
    """
    result = []
    for a, b in zip_longest(reversed(shape_a), reversed(shape_b), fillvalue=1):
        if a == b or b == 1:
            result.append(a)
        elif a == 1:
            result.append(b)
        else:
            return None
    return tuple(reversed(result))
