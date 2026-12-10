"""Static dense reservoir (non-evolved baseline)."""

import numpy as np

from core.traits import ESNTrait


class DenseReservoir(ESNTrait):
    """Fully connected reservoir with uniform random weights."""

    def __init__(self, use_spectral_radius: bool = True, *args, **kwargs):
        self.use_spectral_radius = use_spectral_radius
        self._W_cache = None
        self._topology_changed = True
        super().__init__(*args, **kwargs)

    @property
    def sparsity(self) -> float:
        n = self.size
        return 1.0 - np.count_nonzero(self.W) / (n * n) if n > 0 else 1.0

    def _init_topology(self, init_size: int):
        self.W = np.random.uniform(-1.0, 1.0, (init_size, init_size))
        if not self.use_spectral_radius:
            self.W *= self.spectral_radius

    def _scale_spectral_radius(self) -> np.ndarray:
        current = np.max(np.abs(np.linalg.eigvals(self.W)))
        return self.W * self.spectral_radius / current if current > 1e-9 else self.W

    def _compute_recurrence(self) -> np.ndarray:
        if self._topology_changed:
            self._W_cache = self._scale_spectral_radius() if self.use_spectral_radius else self.W
            self._topology_changed = False
        return self._W_cache @ self.state
