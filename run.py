"""Run one fixed-parameter experiment across seeds."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

from utils.config import Task, add_common_args, apply_overrides, load_config
from utils.runner import collect


def _summary(runs: list[dict], cfg: dict) -> dict:
    metric = "test_vpt_mean" if cfg["data"]["task_type"] == Task.AUTONOMOUS else "test_nrmse"
    values = np.array([r[metric] for r in runs], dtype=float)
    return {
        "metric": metric,
        "mean": float(values.mean()),
        "sem": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
        "final_size_mean": float(np.mean([r["final_size"] for r in runs])),
        "evol_time_mean": float(np.mean([r["evol_time"] for r in runs])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", help="output directory (default: logs/<study_name>)")
    parser.add_argument("--save-models", dest="save_models", help="directory for final .pkl models")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(args.config), args)
    study = cfg["hpo"]["study_name"]
    out_dir = args.out or os.path.join("logs", study)
    os.makedirs(out_dir, exist_ok=True)

    seeds = cfg["experiment"]["seeds"]
    workers = args.workers or min(len(seeds), os.cpu_count() or 1)

    def model_path(seed):
        if not args.save_models:
            return None
        return os.path.join(args.save_models, f"seed{seed}.pkl")

    print(f"run: {study} | task={cfg['data']['task_name']} | seeds={seeds} | "
          f"evolve={cfg['evolution']['enabled']} | mode={cfg['reservoir']['mode']}")

    runs = []
    if workers <= 1:
        runs = [collect(cfg, seed, model_path=model_path(seed)) for seed in seeds]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(collect, cfg, seed, None, model_path(seed)): seed
                       for seed in seeds}
            for future in as_completed(futures):
                runs.append(future.result())
        runs.sort(key=lambda r: r["seed"])

    summary = _summary(runs, cfg)
    payload = {
        "study": study,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": args.config,
        "runs": runs,
        "summary": summary,
    }

    path = os.path.join(out_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

    for r in runs:
        print(f"  seed {r['seed']:>4} | size {r['final_size']:>3} | cycles {r['n_cycles']:>3} | "
              f"test NRMSE {r['test_nrmse']:.5f} | test VPT {r['test_vpt_mean']:.3f} | "
              f"{r['evol_time']:.1f}s")
    print(f"{summary['metric']}: {summary['mean']:.5f} +/- {summary['sem']:.5f}")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
