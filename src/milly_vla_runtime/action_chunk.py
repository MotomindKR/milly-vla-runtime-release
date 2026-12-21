from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PolicyActionChunk:
    original_actions: NDArray[np.float32]
    actions: NDArray[np.float32]
