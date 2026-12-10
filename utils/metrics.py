"""Evaluation metrics: NRMSE and Valid Prediction Time (VPT)."""

from dataclasses import dataclass

import numpy as np

from utils.config import Task


@dataclass(frozen=True)
class Results:
    """Container for ESN performance and timing metrics."""

    nrmse: float
    mse: float
    vpt_std: float
    vpt_mean: float
    t_train: float
    t_eval: float

    @classmethod
    def fail(cls):
        return cls(nrmse=np.inf, mse=np.inf, vpt_std=0.0, vpt_mean=0.0,
                   t_train=0.0, t_eval=0.0)

    def better_than(self, other: "Results", task_type: Task, allow_equal: bool = False) -> bool:
        """Evolution acceptance rule.

        VPT is discrete (integer steps), so ties are common; NRMSE breaks them.
        """
        if task_type == Task.AUTONOMOUS:
            if self.vpt_mean != other.vpt_mean:
                return self.vpt_mean >= other.vpt_mean if allow_equal else self.vpt_mean > other.vpt_mean
            return self.nrmse <= other.nrmse if allow_equal else self.nrmse < other.nrmse

        return self.nrmse <= other.nrmse if allow_equal else self.nrmse < other.nrmse


def compute_mse_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true).squeeze()
    y_pred = np.asarray(y_pred).squeeze()

    mse = np.mean((y_true - y_pred) ** 2)
    variance = np.var(y_true)
    nrmse = np.inf if variance == 0 else np.sqrt(mse) / np.sqrt(variance)
    return float(mse), float(nrmse)


def compute_vpt(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
    """Valid Prediction Time, Pathak et al. (2018) eq. 14.

    E(t) = ||u_pred(t) - u_true(t)||_2 / <||u_true(t)||^2>^(1/2)
    VPT is the first t at which E(t) exceeds `threshold`.
    """
    y_true = np.asarray(y_true).squeeze()
    y_pred = np.asarray(y_pred).squeeze()

    rms_sq = np.mean(y_true ** 2) if y_true.ndim == 1 else np.mean(np.sum(y_true ** 2, axis=-1))
    if rms_sq == 0:
        return 0.0

    with np.errstate(over="ignore", invalid="ignore"):
        squared_errors = (y_true - y_pred) ** 2
        invalid = ~np.isfinite(squared_errors)
        if squared_errors.ndim > 1:
            squared_errors = squared_errors.sum(axis=-1)
            invalid = invalid.any(axis=-1)

        error = np.sqrt(squared_errors / rms_sq)
        error[invalid] = threshold + 1.0
        exceeded = error > threshold

    return int(np.argmax(exceeded)) if np.any(exceeded) else len(error)
