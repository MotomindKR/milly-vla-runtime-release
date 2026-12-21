from typing import Any

import numpy as np


def vector(value: Any, size: int, name: str) -> tuple[float, ...]:
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return tuple(float(x) for x in array)
