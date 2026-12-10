"""Bayesian hyperparameter search (Optuna TPE), one study per HPO seed."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import optuna

from core.evolution import evolve_reservoir
from utils.config import add_common_args, apply_overrides, load_config
from utils.data_loader import Data
from utils.runner import build_reservoir, safe_validation

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sample_params(trial: optuna.Trial, space: dict) -> dict:
    params = {}
    for name, spec in space.items():
        distribution = spec.get("distribution", "uniform")
        if distribution == "log_uniform":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=True)
        elif distribution == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"])
        else:
            params[name] = trial.suggest_float(name, spec["low"], spec["high"])
    return params


def objective(trial: optuna.Trial, cfg: dict, datasets: dict) -> float:
    params = _sample_params(trial, cfg["hpo"]["search_space"])
    metric = cfg["hpo"]["metric_name"]

    scores = []
    for seed, D in datasets.items():
        np.random.seed(seed)
        res = build_reservoir(cfg, D, params)
        if cfg["evolution"]["enabled"]:
            res = evolve_reservoir(
                res, cfg, lambda candidate: safe_validation(candidate, D, cfg), seed=seed
            )
        scores.append(getattr(res.run_validation(D, cfg), metric))

    return float(np.mean(scores))


def run_study(hpo_seed: int, cfg: dict) -> dict:
    datasets = {seed: Data(cfg, seed=seed) for seed in cfg["experiment"]["seeds"]}

    study = optuna.create_study(
        direction=cfg["hpo"]["direction"],
        sampler=optuna.samplers.TPESampler(seed=hpo_seed),
    )
    study.optimize(lambda trial: objective(trial, cfg, datasets),
                   n_trials=cfg["hpo"]["n_trials"])

    reverse = cfg["hpo"]["direction"] == "maximize"
    completed = [t for t in study.trials if t.value is not None]
    top = sorted(completed, key=lambda t: t.value, reverse=reverse)[:10]

    return {
        "hpo_seed": hpo_seed,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "top_trials": [
            {"number": t.number, "value": t.value, "params": t.params} for t in top
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--trials", type=int, help="override hpo.n_trials")
    parser.add_argument("--out", help="output directory (default: logs/<study_name>)")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(args.config), args)
    if args.trials is not None:
        cfg["hpo"]["n_trials"] = args.trials
    study_name = cfg["hpo"]["study_name"]
    out_dir = args.out or os.path.join("logs", study_name)
    os.makedirs(out_dir, exist_ok=True)

    hpo_seeds = cfg["hpo"]["hpo_seeds"]
    print(f"hpo: {study_name} | hpo_seeds={hpo_seeds} | trials={cfg['hpo']['n_trials']} | "
          f"direction={cfg['hpo']['direction']}")

    with ProcessPoolExecutor(max_workers=len(hpo_seeds)) as pool:
        results = list(pool.map(run_study, hpo_seeds, [cfg] * len(hpo_seeds)))

    for result in results:
        path = os.path.join(out_dir, f"hpo_seed{result['hpo_seed']}.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  seed {result['hpo_seed']:>3} | best {cfg['hpo']['metric_name']}="
              f"{result['best_value']:.6f} | {result['best_params']}")

    payload = {study_name: {str(r["hpo_seed"]): r["best_params"] for r in results}}
    path = os.path.join(out_dir, "best_params.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

    summary = {
        "study": study_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "metric": cfg["hpo"]["metric_name"],
        "direction": cfg["hpo"]["direction"],
        "hpo_seeds": results,
    }
    with open(os.path.join(out_dir, "hpo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
