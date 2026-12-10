"""Decoupled reservoir made of independent 2x2 rotation blocks (static baseline)."""

import numpy as np

from core.traits import ESNTrait


class BlockReservoir(ESNTrait):
    """Each pair of nodes rotates independently inside its 2x2 block."""

    def __init__(self, *args, **kwargs):
        self._buffer = None
        super().__init__(*args, **kwargs)

    @property
    def sparsity(self) -> float:
        n = self.size
        return 1.0 - 2.0 / n if n > 0 else 1.0

    def _init_topology(self, init_size: int):
        self.angles = np.random.uniform(0, np.pi, init_size // 2)
        self._update_cache()

    def _update_cache(self) -> None:
        self._c = np.cos(self.angles) * self.spectral_radius
        self._s = np.sin(self.angles) * self.spectral_radius
        self._buffer = np.empty_like(self.state)

    def _compute_recurrence(self) -> np.ndarray:
        x_even = self.state[0::2]
        x_odd = self.state[1::2]
        self._buffer[0::2] = self._c * x_even + self._s * x_odd
        self._buffer[1::2] = -self._s * x_even + self._c * x_odd
        return self._buffer
