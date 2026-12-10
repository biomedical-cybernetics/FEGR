"""Base classes for the echo state network and its evolvable variant."""

import os
import pickle
import time
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.linalg import LinAlgWarning, lstsq, solve

from utils.config import Task
from utils.metrics import Results, compute_mse_nrmse, compute_vpt


class ESNTrait(ABC):
    """Core interface for Echo State Networks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        leaking_rate: float,
        spectral_radius: float,
        ridge: float,
        init_size: int = 2,
        input_weight_scale: float = 0.1,
        bias_scale: float = 0.1,
        p_input: float = 1.0,
        p_output: float = 1.0,
        *args,
        **kwargs,
    ):
        self.leaking_rate = leaking_rate
        self.spectral_radius = spectral_radius
        self.ridge = ridge
        self.input_weight_scale = input_weight_scale
        self.bias_scale = bias_scale
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.p_input = p_input
        self.p_output = p_output

        if init_size < 2:
            raise ValueError("Reservoir size must be at least 2")

        self.Win = np.random.uniform(-1, 1, (init_size, input_dim)) * self.input_weight_scale
        self.bias = np.random.uniform(-1, 1, init_size) * self.bias_scale
        self.state = np.zeros(init_size)
        self.Wout = None

        self.val_results = None
        self.test_results = None

        # None means every node is active (p = 1.0).
        self.input_mask = None
        self.output_mask = None

        self._init_topology(init_size)

        if p_input < 1.0:
            active = np.random.random((init_size, input_dim)) < p_input
            for i in range(input_dim):
                if not active[:, i].any():
                    active[np.random.randint(0, init_size), i] = True
            self.Win[~active] = 0.0
            self.input_mask = active.any(axis=1)

        if p_output < 1.0:
            active = np.random.random((init_size, output_dim)) < p_output
            for j in range(output_dim):
                if not active[:, j].any():
                    active[np.random.randint(0, init_size), j] = True
            self.output_mask = active

    def reset_state(self) -> None:
        self.state = np.zeros(self.size)

    @abstractmethod
    def _init_topology(self, init_size: int):
        """Initialise the recurrent weight structure."""

    @abstractmethod
    def _compute_recurrence(self) -> np.ndarray:
        """Return W @ state for this reservoir's weight structure."""

    def step(self, u: np.ndarray) -> np.ndarray:
        recurrence = self._compute_recurrence()
        new_state = np.tanh(recurrence + (self.Win @ u) + self.bias)
        self.state = (1 - self.leaking_rate) * self.state + self.leaking_rate * new_state
        if self.output_mask is not None:
            return self.state[self.output_mask.any(axis=1)]
        return self.state

    @property
    def size(self) -> int:
        return len(self.state)

    @property
    @abstractmethod
    def sparsity(self) -> float:
        """Fraction of zero entries in the recurrent weight matrix."""

    @property
    def readout_size(self) -> int:
        return int(self.output_mask.any(axis=1).sum()) if self.output_mask is not None else self.size

    def save_to_disk(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load_from_disk(filepath: str):
        with open(filepath, "rb") as f:
            return pickle.load(f)

    def _collect_states(
        self, D: Any, snapshot_steps: set[int] | None = None
    ) -> tuple[np.ndarray, int, dict[int, np.ndarray]]:
        """Drive the reservoir and collect the readout features.

        `snapshot_steps` saves the full internal state at selected timesteps; the
        closed-loop evaluator needs these to restart each chunk from the exact
        state the readout was trained on.
        """
        in_size = 1 if D.u.ndim == 1 else D.u.shape[1]
        total_len = D.data.shape[0]

        X_states = np.zeros((1 + in_size + self.readout_size, total_len))
        X_states[0, 1:] = 1.0
        if D.u.ndim > 1:
            X_states[1 : 1 + in_size, 1:] = D.u.T[:, :-1]
        else:
            X_states[1 : 1 + in_size, 1:] = D.u[:-1]

        self.reset_state()
        snapshots: dict[int, np.ndarray] = {}
        for t in range(total_len - 1):
            if snapshot_steps and (t + 1) in snapshot_steps:
                snapshots[t + 1] = self.state.copy()
            X_states[1 + in_size :, t + 1] = self.step(D.u[t])

        return X_states, in_size, snapshots

    def _train_readout(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Ridge regression, exploiting the symmetry of X X^T + lambda I."""
        A = X @ X.T + self.ridge * np.eye(X.shape[0], dtype=np.float64)
        B = Y @ X.T

        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=LinAlgWarning)
            try:
                return solve(A, B.T, assume_a="pos").T
            except (LinAlgWarning, np.linalg.LinAlgError):
                return lstsq(A, B.T, lapack_driver="gelsy")[0].T

    def _run_task(
        self, warmup_end: int, train_end: int, eval_end: int, D: Any, cfg: dict
    ) -> Results:
        is_autonomous = cfg["data"]["task_type"] == Task.AUTONOMOUS

        d0 = time.process_time()
        if is_autonomous:
            chunk_size = cfg["data"]["chunk_size"]
            num_chunks = cfg["data"]["num_chunks"]
            snapshot_steps = {train_end + c * chunk_size for c in range(num_chunks)}
        else:
            snapshot_steps = None
        X_states, in_size, snapshots = self._collect_states(D, snapshot_steps)

        X_train = X_states[:, warmup_end:train_end]
        Y_train_target = np.atleast_2d(D.data[warmup_end:train_end].T)
        self.Wout = self._train_readout(X_train, Y_train_target)

        d1 = time.process_time()
        if not is_autonomous:
            Y_predicted = (self.Wout @ X_states[:, train_end:eval_end]).T
            Y_target = D.data[train_end:eval_end]
            mse, nrmse = compute_mse_nrmse(Y_target, Y_predicted)
            vpt_mean, vpt_std = 0.0, 0.0
        else:
            W_bias = self.Wout[:, 0]
            W_in = self.Wout[:, 1 : 1 + in_size]
            W_res = self.Wout[:, 1 + in_size :]

            num_chunks = cfg["data"]["num_chunks"]
            chunk_size = cfg["data"]["chunk_size"]
            vpt_threshold = cfg["data"]["vpt_threshold"]

            mse, nrmse = 0.0, 0.0
            vpt = []
            for c in range(num_chunks):
                eval_start = train_end + c * chunk_size
                chunk_end = eval_start + chunk_size
                if chunk_end > eval_end:
                    break

                Y_target = D.data[eval_start:chunk_end]
                Y_predicted = np.zeros(Y_target.shape)

                # state just before eval_start reproduces the training column layout
                self.state = snapshots[eval_start].copy()
                u_t = np.atleast_1d(D.u[eval_start - 1])

                for i in range(chunk_size):
                    x = self.step(u_t)
                    with np.errstate(over="ignore", invalid="ignore"):
                        y_pred = W_bias + (W_in @ u_t) + (W_res @ x)
                    if not np.isfinite(y_pred).all():
                        Y_predicted[i:] = np.nan
                        break
                    Y_predicted[i] = y_pred
                    u_t = y_pred

                vpt.append(compute_vpt(Y_target, Y_predicted, vpt_threshold))

            vpt_mean = float(np.mean(vpt)) if vpt else 0.0
            vpt_std = float(np.std(vpt)) if vpt else 0.0

        d2 = time.process_time()
        return Results(
            nrmse=float(nrmse),
            mse=float(mse),
            vpt_std=float(vpt_std),
            vpt_mean=float(vpt_mean),
            t_train=d1 - d0,
            t_eval=d2 - d1,
        )

    def run_validation(self, D: Any, cfg: dict) -> Results:
        if self.val_results:
            return self.val_results
        warmup_end = cfg["data"]["warmup"]
        train_end = warmup_end + cfg["data"]["train"]
        valid_end = train_end + cfg["data"]["val"]
        self.val_results = self._run_task(warmup_end, train_end, valid_end, D, cfg)
        return self.val_results

    def run_test(self, D: Any, cfg: dict) -> Results:
        if self.test_results:
            return self.test_results
        warmup_end = cfg["data"]["warmup"]
        train_end = warmup_end + cfg["data"]["train"]
        valid_end = train_end + cfg["data"]["val"]
        test_end = valid_end + cfg["data"]["test"]
        self.test_results = self._run_task(warmup_end, valid_end, test_end, D, cfg)
        return self.test_results


class EvolutionaryReservoirTrait(ESNTrait):
    """ESN whose topology can be grown and pruned by greedy acceptance."""

    @abstractmethod
    def _add_random_node(self) -> bool:
        """Attempt one node addition; return whether it was structurally valid."""

    def add_random_node(self) -> bool:
        self.val_results = None
        self.test_results = None
        return self._add_random_node()

    @abstractmethod
    def _remove_random_node(self, target: int | None = None) -> bool:
        """Attempt one node removal; return whether it was structurally valid."""

    def remove_random_node(self, target: int | None = None) -> bool:
        if self.size <= 2:
            return False
        self.val_results = None
        self.test_results = None
        return self._remove_random_node(target)
