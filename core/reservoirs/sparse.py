"""Sparse reservoirs.

`SparseReservoir` is the paper's method: every recurrent connection is one
(binary), scaled once by theta (node attachment scaling) or rescaled to a
target spectral radius. `StaticSparseReservoir` is the non-evolved baseline,
which by definition uses uniform random weights at a matched density.
"""

import numpy as np
from scipy import sparse

from core.traits import ESNTrait, EvolutionaryReservoirTrait


class SparseReservoir(EvolutionaryReservoirTrait):
    def __init__(
        self,
        init_density: float = 1.0,
        prob_incoming: float = 0.5,
        use_spectral_radius: bool = True,
        constant_input: bool = False,
        *args,
        **kwargs,
    ):
        self.init_density = init_density
        self.prob_incoming = prob_incoming
        self.use_spectral_radius = use_spectral_radius
        self.constant_input = constant_input
        super().__init__(*args, **kwargs)

        # Table V ablation: replace uniform Win entries by their constant sign.
        if self.constant_input:
            self.Win = np.where(self.Win != 0.0, self.input_weight_scale, 0.0)

    @property
    def sparsity(self) -> float:
        n = self.size
        return 1.0 - len(self.sp_data) / (n * n) if n > 0 else 1.0

    def _init_topology(self, init_size: int):
        total = init_size**2
        num_conn = int(round(self.init_density * total))
        indices = np.random.choice(total, num_conn, replace=False) if num_conn else np.array([], dtype=int)

        self.sp_rows = (indices // init_size).astype(int)
        self.sp_cols = (indices % init_size).astype(int)
        self.sp_data = np.ones(num_conn)          # binary recurrent weights
        self.W_csr = None
        self._topology_changed = True

        if not self.use_spectral_radius:
            self.sp_data *= self.spectral_radius  # theta, applied once at creation

    def _scale_spectral_radius(self) -> np.ndarray:
        W = sparse.csr_matrix((self.sp_data, (self.sp_rows, self.sp_cols)),
                              shape=(self.size, self.size))
        try:
            if self.size <= 5:
                eigenvalues = np.linalg.eigvals(W.toarray())
                current = np.max(np.abs(eigenvalues))
            else:
                current = np.abs(sparse.linalg.eigs(W, k=1, which="LM", return_eigenvectors=False)[0])
            if current > 1e-9:
                return self.sp_data * self.spectral_radius / current
        except sparse.linalg.ArpackNoConvergence:
            pass
        return self.sp_data

    def _compute_recurrence(self) -> np.ndarray:
        if self._topology_changed:
            data = self._scale_spectral_radius() if self.use_spectral_radius else self.sp_data
            self.W_csr = sparse.csr_matrix((data, (self.sp_rows, self.sp_cols)),
                                           shape=(self.size, self.size))
            self._topology_changed = False
        return self.W_csr.dot(self.state)

    def _new_input_row(self) -> np.ndarray:
        """Input weights for a newly added node (uniform, or constant for Table V)."""
        if self.input_mask is None:
            values = np.ones(self.input_dim) if self.constant_input else np.random.uniform(-1, 1, self.input_dim)
            return (values * self.input_weight_scale).reshape(1, -1)

        active = np.random.random(self.input_dim) < self.p_input
        if not active.any():
            active[np.random.randint(self.input_dim)] = True
        values = np.ones(active.sum()) if self.constant_input else np.random.uniform(-1, 1, active.sum())
        row = np.zeros(self.input_dim)
        row[active] = values * self.input_weight_scale
        return row.reshape(1, -1)

    def _add_random_node(self) -> bool:
        k = self.size

        row = self._new_input_row()
        self.Win = np.vstack([self.Win, row])
        if self.input_mask is not None:
            self.input_mask = np.append(self.input_mask, row.any())

        self.bias = np.append(self.bias, np.random.uniform(-1, 1) * self.bias_scale)
        self.state = np.append(self.state, 0.0)

        if self.output_mask is not None:
            new_out = np.array([[np.random.random() < self.p_output
                                 for _ in range(self.output_mask.shape[1])]])
            self.output_mask = np.vstack([self.output_mask, new_out])

        # Attach to 1-5 existing nodes, each edge directed in or out at random.
        num_targets = np.random.randint(1, min(6, k + 1))
        targets = np.random.choice(k + 1, num_targets, replace=False)
        incoming = np.random.binomial(1, self.prob_incoming, size=len(targets))
        new_rows = np.where(incoming == 1, targets, k)
        new_cols = np.where(incoming == 1, k, targets)

        self.sp_rows = np.append(self.sp_rows, new_rows)
        self.sp_cols = np.append(self.sp_cols, new_cols)
        new_data = np.ones(len(new_rows))
        if not self.use_spectral_radius:
            new_data *= self.spectral_radius
        self.sp_data = np.append(self.sp_data, new_data)

        self._topology_changed = True
        return True

    def _remove_random_node(self, target: int | None = None) -> bool:
        target = np.random.choice(self.size) if target is None else target

        for i in range(self.input_dim):
            if (self.Win[:, i] != 0).sum() == 1 and self.Win[target, i] != 0:
                return False
        if self.output_mask is not None:
            for j in range(self.output_mask.shape[1]):
                if self.output_mask[:, j].sum() == 1 and self.output_mask[target, j]:
                    return False

        self.Win = np.delete(self.Win, target, axis=0)
        self.bias = np.delete(self.bias, target)
        self.state = np.delete(self.state, target)

        if self.input_mask is not None:
            self.input_mask = np.delete(self.input_mask, target)
        if self.output_mask is not None:
            self.output_mask = np.delete(self.output_mask, target, axis=0)

        keep = (self.sp_rows != target) & (self.sp_cols != target)
        self.sp_rows = self.sp_rows[keep]
        self.sp_cols = self.sp_cols[keep]
        self.sp_data = self.sp_data[keep]
        self.sp_rows[self.sp_rows > target] -= 1
        self.sp_cols[self.sp_cols > target] -= 1

        self._topology_changed = True
        return True


class StaticSparseReservoir(ESNTrait):
    """Non-evolved sparse reservoir with uniform random recurrent weights."""

    def __init__(self, init_density: float = 0.02, use_spectral_radius: bool = True,
                 *args, **kwargs):
        self.init_density = init_density
        self.use_spectral_radius = use_spectral_radius
        super().__init__(*args, **kwargs)

    @property
    def sparsity(self) -> float:
        n = self.size
        return 1.0 - len(self.sp_data) / (n * n) if n > 0 else 1.0

    def _init_topology(self, init_size: int):
        total = init_size**2
        num_conn = int(round(self.init_density * total))
        indices = np.random.choice(total, num_conn, replace=False) if num_conn else np.array([], dtype=int)

        self.sp_rows = (indices // init_size).astype(int)
        self.sp_cols = (indices % init_size).astype(int)
        self.sp_data = np.random.uniform(-1, 1, num_conn)
        self.W_csr = None
        self._topology_changed = True

        if not self.use_spectral_radius:
            self.sp_data *= self.spectral_radius

    def _scale_spectral_radius(self) -> np.ndarray:
        W = sparse.csr_matrix((self.sp_data, (self.sp_rows, self.sp_cols)),
                              shape=(self.size, self.size))
        try:
            if self.size <= 5:
                eigenvalues = np.linalg.eigvals(W.toarray())
                current = np.max(np.abs(eigenvalues))
            else:
                current = np.abs(sparse.linalg.eigs(W, k=1, which="LM", return_eigenvectors=False)[0])
            if current > 1e-9:
                return self.sp_data * self.spectral_radius / current
        except sparse.linalg.ArpackNoConvergence:
            pass
        return self.sp_data

    def _compute_recurrence(self) -> np.ndarray:
        if self._topology_changed:
            data = self._scale_spectral_radius() if self.use_spectral_radius else self.sp_data
            self.W_csr = sparse.csr_matrix((data, (self.sp_rows, self.sp_cols)),
                                           shape=(self.size, self.size))
            self._topology_changed = False
        return self.W_csr.dot(self.state)
