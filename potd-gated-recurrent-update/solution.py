import math
from typing import Tuple


def _sigmoid(val: float) -> float:
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    exp_val = math.exp(val)
    return exp_val / (1.0 + exp_val)


def gated_recurrent_update(
    x: float,
    h: float,
    wz: float,
    uz: float,
    bz: float,
    wr: float,
    ur: float,
    br: float,
    wh: float,
    uh: float,
    bh: float,
) -> Tuple[float, float, float, float]:
    """
    Scalar GRU cell step.

    z = sigmoid(wz*x + uz*h + bz)
    r = sigmoid(wr*x + ur*h + br)
    h_candidate = tanh(wh*x + uh*(r*h) + bh)
    h_prime = (1-z)*h + z*h_candidate

    Return (z, r, h_candidate, h_prime).
    """
    z = _sigmoid(wz * x + uz * h + bz)
    r = _sigmoid(wr * x + ur * h + br)
    h_candidate = math.tanh(wh * x + uh * (r * h) + bh)
    h_prime = (1.0 - z) * h + z * h_candidate
    return (z, r, h_candidate, h_prime)
