"""Configuration loading and command-line overrides."""

import copy
import json
from enum import Enum, unique

import yaml


@unique
class Task(Enum):
    REGRESSION = 1      # teacher-forced, NRMSE
    AUTONOMOUS = 2      # closed-loop, VPT


# Everything a config may omit. A config file only needs to state what differs.
DEFAULT_PARAMS = {
    "leaking_rate": 0.3,
    "spectral_radius": 0.9,       # rho_target for spectral-radius scaling, theta for node attachment
    "ridge": 1e-6,
    "input_weight_scale": 0.1,
    "bias_scale": 0.1,
}

DEFAULTS = {
    "data": {
        "task_type": "regression",   # evolution/HPO protocol; evaluate.py can override
        "warmup": 500,
        "train": 2000,
        "val": 2000,
        "test": 2000,
        "num_chunks": 20,
        "vpt_threshold": 0.4,
    },
    "reservoir": {
        "mode": "sparse",            # sparse | sparse_static | dense | block
        "init_size": 2,
        "init_density": 1.0,
        "p_input": 1.0,
        "p_output": 1.0,
        "use_spectral_radius": False,
        "constant_input": False,
        "prob_incoming": 0.5,
    },
    "experiment": {
        "seeds": [42, 123, 456],
    },
    "final_eval": {
        "seeds": [1, 2, 3, 4, 5, 6],
    },
    "evolution": {
        "enabled": True,
        "cycles": 1000,
        "s_add": 25,
        "s_delete": 0.5,
        "max_size": 100,
        "yadav_addition": False,
        "early_stopping_patience": 25,
    },
    "hpo": {
        "study_name": "experiment",
        "hpo_seeds": [10, 20, 30, 40, 50],
        "n_trials": 100,
        "search_space": {
            "input_weight_scaling": {"distribution": "log_uniform", "low": 1e-3, "high": 2.0},
            "bias_scaling": {"distribution": "uniform", "low": 0.0, "high": 2.0},
            "spectral_radius": {"distribution": "uniform", "low": 0.1, "high": 1.5},
            "leaking_rate": {"distribution": "uniform", "low": 0.01, "high": 1.0},
            "ridge": {"distribution": "log_uniform", "low": 1e-10, "high": 1e2},
        },
    },
    "params": dict(DEFAULT_PARAMS),
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        user = yaml.safe_load(f) or {}
    cfg = _deep_merge(DEFAULTS, user)
    explicit = cfg["data"].pop("task_type", "regression")
    set_protocol(cfg, "vpt" if explicit == "autonomous" else "nrmse")
    return cfg


def set_protocol(cfg: dict, protocol: str) -> None:
    """protocol: 'nrmse' (teacher-forced) or 'vpt' (closed-loop)."""
    cfg["data"]["task_type"] = Task.AUTONOMOUS if protocol == "vpt" else Task.REGRESSION
    if cfg["data"]["task_type"] == Task.AUTONOMOUS:
        cfg["hpo"]["direction"] = "maximize"
        cfg["hpo"]["metric_name"] = "vpt_mean"
    else:
        cfg["hpo"]["direction"] = "minimize"
        cfg["hpo"]["metric_name"] = "nrmse"


def resolve_params(cfg: dict, override: dict | None = None) -> dict:
    """Merge config defaults with a flat or HPO-style parameter dict."""
    params = dict(cfg["params"])

    if override:
        # HPO logs use `input_weight_scaling` / `bias_scaling`; the reservoir
        # constructor uses `input_weight_scale` / `bias_scale`.
        aliases = {"input_weight_scaling": "input_weight_scale", "bias_scaling": "bias_scale"}
        for source, target in aliases.items():
            if source in override:
                params[target] = override[source]
        for key in DEFAULT_PARAMS:
            if key in override:
                params[key] = override[key]

    for key, value in DEFAULT_PARAMS.items():
        params.setdefault(key, value)
    return {key: params[key] for key in DEFAULT_PARAMS}


def read_params_file(path: str, study_name: str | None = None) -> dict:
    """Read a flat params JSON or a {study: {hpo_seed: params}} file.

    For the latter, one HPO seed's parameters are returned.
    """
    with open(path) as f:
        payload = json.load(f)

    if study_name and study_name in payload:
        payload = payload[study_name]

    if payload and all(isinstance(v, dict) for v in payload.values()):
        payload = next(iter(payload.values()))

    return payload


def add_common_args(parser, *, with_seeds: bool = True) -> None:
    parser.add_argument("config", help="path to a YAML config")
    parser.add_argument("--io", choices=["dense", "sparse"], help="input/output density")
    parser.add_argument("--scaling", choices=["ncs", "sr"], help="node attachment vs spectral radius")
    parser.add_argument("--addition", choices=["full", "single"], help="exhaustive vs early-stop")
    parser.add_argument("--win", choices=["uniform", "binary"], help="input weight type")
    parser.add_argument("--mode", choices=["sparse", "sparse_static", "dense", "block"])
    parser.add_argument("--rho-range", metavar="LOW,HIGH", help="spectral_radius search range")
    parser.add_argument("--narma-order", type=int, dest="narma_order")
    parser.add_argument("--observed-dim", dest="observed_dim", help="comma-separated indices")
    parser.add_argument("--max-size", type=int, dest="max_size")
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--init-size", type=int, dest="init_size")
    parser.add_argument("--init-density", type=float, dest="init_density")
    parser.add_argument("--no-evolve", action="store_true", dest="no_evolve")
    if with_seeds:
        parser.add_argument("--seeds", help="comma-separated seeds")
    parser.add_argument("--params", help="JSON file with hyperparameters")


def apply_overrides(cfg: dict, args) -> dict:
    reservoir = cfg["reservoir"]
    evolution = cfg["evolution"]
    data = cfg["data"]

    if args.io:
        reservoir["p_input"] = reservoir["p_output"] = 1.0 if args.io == "dense" else 0.5
    if args.scaling:
        reservoir["use_spectral_radius"] = args.scaling == "sr"
    if args.addition:
        evolution["yadav_addition"] = args.addition == "single"
    if args.win:
        reservoir["constant_input"] = args.win == "binary"
    if args.mode:
        reservoir["mode"] = args.mode
    if args.narma_order is not None:
        data["order"] = args.narma_order
    if args.observed_dim is not None:
        dims = [int(x) for x in args.observed_dim.split(",")]
        data["observed_dim"] = dims if len(dims) > 1 else dims[0]
    if args.max_size is not None:
        evolution["max_size"] = args.max_size
    if args.cycles is not None:
        evolution["cycles"] = args.cycles
    if args.init_size is not None:
        reservoir["init_size"] = args.init_size
    if args.init_density is not None:
        reservoir["init_density"] = args.init_density
    if args.no_evolve:
        evolution["enabled"] = False
    if args.rho_range:
        low, high = (float(x) for x in args.rho_range.split(","))
        cfg["hpo"]["search_space"]["spectral_radius"].update({"low": low, "high": high})
    if getattr(args, "seeds", None):
        cfg["experiment"]["seeds"] = [int(x) for x in args.seeds.split(",")]
    if args.params:
        cfg["params"].update(read_params_file(args.params, cfg["hpo"].get("study_name")))
    return cfg
