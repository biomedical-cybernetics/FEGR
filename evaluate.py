"""Final evaluation under an explicit protocol.

Evolution always follows the config protocol (teacher-forced NRMSE in the
paper). `--protocol` changes only how the final test is scored:

    python evaluate.py configs/santafe.yaml --params logs/<study>/best_params.json --protocol vpt
    python evaluate.py configs/narma.yaml --model model.pkl --protocol nrmse --seeds 1
"""

import argparse
import copy
import json
import os
import pickle

import numpy as np

from utils.config import Task, add_common_args, apply_overrides, load_config, set_protocol
from utils.runner import collect


def _normalize_params(payload: dict, study: str, hpo_seed: int | None) -> dict[int, dict]:
    """Return {hpo_seed: params} from any of the supported JSON shapes."""
    if study in payload:
        payload = payload[study]

    if payload and all(str(k).isdigit() for k in payload):
        studies = {int(k): v for k, v in payload.items()}
    else:
        studies = {0: payload}

    if hpo_seed is not None:
        studies = {k: v for k, v in studies.items() if k == hpo_seed}
    return studies


def _eval_config(cfg: dict, protocol: str) -> dict:
    """Copy of the config with only the evaluation protocol changed."""
    eval_cfg = copy.deepcopy(cfg)
    set_protocol(eval_cfg, protocol)
    if eval_cfg["data"]["task_type"] == Task.AUTONOMOUS:
        test = eval_cfg["data"]["test"]
        chunks = eval_cfg["data"]["num_chunks"]
        if test % chunks != 0:
            print(f"warning: test={test} is not divisible by num_chunks={chunks}")
        eval_cfg["data"]["chunk_size"] = test // chunks
    return eval_cfg


def _summary(runs: list[dict], protocol: str) -> dict:
    metric = "test_vpt_mean" if protocol == "vpt" else "test_nrmse"
    values = np.array([r[metric] for r in runs], dtype=float)
    return {
        "metric": metric,
        "mean": float(values.mean()),
        "sem": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
        "n": int(len(values)),
    }


def _load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--protocol", choices=["nrmse", "vpt"], default="nrmse")
    parser.add_argument("--model", help="evaluate one saved .pkl instead of re-running")
    parser.add_argument("--hpo-seed", type=int, dest="hpo_seed")
    parser.add_argument("--out", help="output directory (default: logs/<study_name>)")
    args = parser.parse_args()

    params_path = args.params
    args.params = None  # evaluated explicitly below; keep cfg["params"] clean
    cfg = apply_overrides(load_config(args.config), args)
    if args.seeds:
        cfg["final_eval"]["seeds"] = [int(x) for x in args.seeds.split(",")]

    study = cfg["hpo"]["study_name"]
    out_dir = args.out or os.path.join("logs", study)
    os.makedirs(out_dir, exist_ok=True)

    seeds = cfg["final_eval"]["seeds"]
    payload = {"study": study, "protocol": args.protocol, "seeds": seeds, "groups": {}}

    if args.model:
        from utils.data_loader import Data

        seed = seeds[0]
        D = Data(cfg, seed=seed)
        res = _load_model(args.model)
        res.val_results = None
        res.test_results = None
        test = res.run_test(D, _eval_config(cfg, args.protocol))
        run = {
            "seed": seed,
            "final_size": res.size,
            "test_nrmse": test.nrmse,
            "test_vpt_mean": test.vpt_mean,
            "train_time": test.t_train,
            "eval_time": test.t_eval,
        }
        payload["groups"]["model"] = {"runs": [run], "summary": _summary([run], args.protocol)}
        print(f"model={args.model} | size={res.size} | "
              f"NRMSE={test.nrmse:.6f} | VPT={test.vpt_mean:.3f}")
    else:
        if not params_path:
            parser.error("--params or --model is required")

        with open(params_path) as f:
            raw = json.load(f)
        studies = _normalize_params(raw, study, args.hpo_seed)

        for hpo_seed, params in sorted(studies.items()):
            runs = [
                collect(cfg, seed, params, eval_protocol=args.protocol)
                for seed in seeds
            ]
            summary = _summary(runs, args.protocol)
            payload["groups"][str(hpo_seed)] = {"params": params, "runs": runs, "summary": summary}
            print(f"  hpo_seed {hpo_seed:>3} | {summary['metric']}="
                  f"{summary['mean']:.6f} +/- {summary['sem']:.6f} (n={summary['n']})")

    path = os.path.join(out_dir, f"eval_{args.protocol}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
