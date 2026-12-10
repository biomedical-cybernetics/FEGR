"""Dataset loading and z-score normalization (statistics from the train split)."""

import pickle

import numpy as np

from utils.datasets import (
    generate_lorenz63,
    generate_lorenz96,
    generate_mackey_glass,
    generate_narma,
)

_GENERATORS = {
    "narma": generate_narma,
    "lorenz63": generate_lorenz63,
    "lorenz96": generate_lorenz96,
    "mackey_glass": generate_mackey_glass,
}

_DATASETS = {
    "santafe_laser": "data/autonomous_santafe_laser.pkl",
}


def _task_key(name: str) -> str:
    return name.lower().replace("-", "_")


class Data:
    def __init__(self, cfg: dict, seed: int | None = None, normalize: bool = True):
        task_name = _task_key(cfg["data"].get("task_name", ""))
        dataset_path = cfg["data"].get("dataset_path", "")

        if task_name in _DATASETS:
            with open(_DATASETS[task_name], "rb") as f:
                raw = pickle.load(f)
        elif task_name and seed is not None:
            raw = _generate_dynamic(cfg, task_name, seed)
        elif dataset_path:
            with open(dataset_path, "rb") as f:
                raw = pickle.load(f)
        else:
            raise ValueError("Config needs 'task_name' (with a seed) or 'dataset_path'.")

        self.data = np.asarray(raw["data"], dtype=np.float64)
        self.u = np.asarray(raw["u"], dtype=np.float64)
        if self.u.ndim == 1:
            self.u = self.u[:, np.newaxis]

        if normalize:
            self._normalize(cfg)

    def _normalize(self, cfg: dict) -> None:
        warmup_end = cfg["data"]["warmup"]
        train_end = warmup_end + cfg["data"]["train"]

        self.u = (self.u - self.u[warmup_end:train_end].mean(axis=0)) / self.u[
            warmup_end:train_end
        ].std(axis=0)
        self.data = (self.data - self.data[warmup_end:train_end].mean(axis=0)) / self.data[
            warmup_end:train_end
        ].std(axis=0)


def _generate_dynamic(cfg: dict, task_name: str, seed: int) -> dict:
    gen = _GENERATORS.get(task_name)
    if gen is None:
        raise ValueError(f"Unknown task_name {task_name!r}. Valid: {list(_GENERATORS)}")

    data = cfg["data"]
    length = data["warmup"] + data["train"] + data["val"] + data["test"]
    kwargs = {"length": length}

    if task_name == "narma" and "order" in data:
        kwargs["order"] = data["order"]
    if task_name == "mackey_glass" and "tau" in data:
        kwargs["tau"] = data["tau"]
    if task_name in ("lorenz63", "lorenz96") and "n" in data:
        kwargs["n"] = data["n"]
    if task_name in ("lorenz63", "lorenz96") and data.get("observed_dim") is not None:
        kwargs["observed_dim"] = data["observed_dim"]

    return gen(seed, **kwargs)
