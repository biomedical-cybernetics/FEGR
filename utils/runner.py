"""Shared reservoir construction and single-run evaluation."""

import copy
from time import process_time

import numpy as np

from core.evolution import evolve_reservoir
from core.factory import create_reservoir
from utils.config import Task, resolve_params, set_protocol
from utils.data_loader import Data
from utils.metrics import Results


def build_reservoir(cfg: dict, D: Data, params: dict | None = None):
    p = resolve_params(cfg, params)
    reservoir_cfg = dict(cfg["reservoir"])
    mode = reservoir_cfg.pop("mode")

    output_dim = D.data.shape[1] if D.data.ndim > 1 else 1
    return create_reservoir(
        mode=mode,
        input_dim=D.u.shape[1],
        output_dim=output_dim,
        leaking_rate=p["leaking_rate"],
        spectral_radius=p["spectral_radius"],
        ridge=p["ridge"],
        input_weight_scale=p["input_weight_scale"],
        bias_scale=p["bias_scale"],
        **reservoir_cfg,
    )


def safe_validation(res, D, cfg) -> Results:
    try:
        return res.run_validation(D, cfg)
    except Exception:
        return Results.fail()


def collect(
    cfg: dict,
    seed: int,
    params: dict | None = None,
    model_path: str | None = None,
    eval_protocol: str | None = None,
) -> dict:
    """One full run: build, optionally evolve, then validate and test.

    Evolution (and validation) always follow the config's protocol, which for
    the paper is teacher-forced NRMSE. `eval_protocol` optionally overrides the
    protocol of the final test only (e.g. closed-loop VPT), leaving the evolved
    reservoir unchanged.
    """
    np.random.seed(seed)
    D = Data(cfg, seed=seed)
    res = build_reservoir(cfg, D, params)

    initial_size = res.size
    cycle_log = []
    evol_time = 0.0

    if cfg["evolution"]["enabled"]:
        t0 = process_time()
        res = evolve_reservoir(
            res, cfg, lambda candidate: safe_validation(candidate, D, cfg),
            seed=seed, cycle_log=cycle_log,
        )
        evol_time = process_time() - t0

    val = res.run_validation(D, cfg)

    test_cfg = cfg
    if eval_protocol is not None:
        test_cfg = copy.deepcopy(cfg)
        set_protocol(test_cfg, eval_protocol)
        if test_cfg["data"]["task_type"] == Task.AUTONOMOUS:
            test_cfg["data"]["chunk_size"] = (
                test_cfg["data"]["test"] // test_cfg["data"]["num_chunks"]
            )
        res.test_results = None

    test = res.run_test(D, test_cfg)

    if model_path:
        res.save_to_disk(model_path)

    return {
        "seed": seed,
        "initial_size": initial_size,
        "final_size": res.size,
        "final_sparsity": res.sparsity,
        "n_cycles": max(len(cycle_log) - 1, 0),
        "evol_time": evol_time,
        "val_nrmse": val.nrmse,
        "val_vpt_mean": val.vpt_mean,
        "test_nrmse": test.nrmse,
        "test_vpt_mean": test.vpt_mean,
        "train_time": test.t_train,
        "eval_time": test.t_eval,
        "params": resolve_params(cfg, params),
    }
