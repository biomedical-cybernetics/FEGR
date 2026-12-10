"""Greedy add/delete evolution of the reservoir topology."""

import copy
from time import process_time

from core.traits import EvolutionaryReservoirTrait


def _record(cycle_log, cycle, res, best_score, n_add, n_del, t_cycle, **extra):
    if cycle_log is None:
        return
    entry = {
        "cycle": cycle,
        "size": res.size,
        "num_add_attempted": extra.pop("n_add_attempted", 0),
        "num_add_accepted": n_add,
        "num_delete_attempted": extra.pop("n_delete_attempted", 0),
        "num_delete_accepted": n_del,
        "best_nrmse": best_score.nrmse if best_score.nrmse != float("inf") else None,
        "best_vpt_mean": best_score.vpt_mean,
        "cycle_time_s": t_cycle,
    }
    entry.update(extra)
    cycle_log.append(entry)


def evolve_reservoir(
    res: EvolutionaryReservoirTrait,
    cfg: dict,
    evaluate_func,
    seed=None,
    cycle_log: list | None = None,
):
    """Grow and prune `res` until it reaches max_size or stops changing.

    `yadav_addition=False` evaluates every proposal in the cycle (exhaustive);
    `True` stops after the first accepted addition (the original PDNE rule).
    """
    best_score = evaluate_func(res)
    _record(cycle_log, 0, res, best_score, 0, 0, 0.0)

    patience = cfg["evolution"].get("early_stopping_patience", 25)
    stagnant = 0
    max_size = cfg["evolution"]["max_size"]

    for cycle in range(cfg["evolution"]["cycles"]):
        t_cycle = process_time()
        num_add = 0
        num_delete = 0

        # Stage 1: additions
        n_add_attempts = 0
        for _ in range(cfg["evolution"]["s_add"]):
            n_add_attempts += 1
            candidate = copy.deepcopy(res)
            if not candidate.add_random_node():
                continue
            new_score = evaluate_func(candidate)
            if not new_score.better_than(best_score, cfg["data"]["task_type"]):
                continue

            best_score = new_score
            res = candidate
            num_add += 1

            if candidate.size == max_size:
                _record(cycle_log, cycle + 1, res, best_score, num_add, 0,
                        process_time() - t_cycle,
                        n_add_attempted=n_add_attempts,
                        terminated_early="max_size")
                return res

            if cfg["evolution"]["yadav_addition"]:
                break

        # Stage 2: deletions
        n_delete_attempts = int(cfg["evolution"]["s_delete"] * res.size)
        for _ in range(n_delete_attempts):
            candidate = copy.deepcopy(res)
            if not candidate.remove_random_node():
                continue
            new_score = evaluate_func(candidate)
            if new_score.better_than(best_score, cfg["data"]["task_type"], allow_equal=True):
                best_score = new_score
                res = candidate
                num_delete += 1

        _record(cycle_log, cycle + 1, res, best_score, num_add, num_delete,
                process_time() - t_cycle, n_add_attempted=n_add_attempts,
                n_delete_attempted=n_delete_attempts)

        if num_add == 0 and num_delete == 0:
            stagnant += 1
            if stagnant >= patience:
                if cycle_log:
                    cycle_log[-1]["terminated_early"] = "stagnation"
                return res
        else:
            stagnant = 0

    return res
