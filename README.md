# FEGR: Fast Evolutionary Growing Reservoir

Minimal code for the experiments in *Fast evolutionary growing reservoir with
scaling-invariant weight sampling and exhaustive node addition*.

The reservoir is evolved by task performance: nodes are added and deleted, and a
change is kept only if it improves validation error. Recurrent connectivity is
**binary** — every existing link has the same magnitude, set once by `theta` at
attachment. There is no weight-distribution menu and no attachment-strategy
menu. The only input-weight choice is uniform (main experiments) or binary
(the `W_in` ablation).

## Install

```bash
conda env create -f environment.yml
conda activate fegr
```

or, with pip:

```bash
pip install -r requirements.txt
```

No compilation, no `graph-tool`, no `numba`.

## Quick start

```bash
# one fixed-parameter run (edit params in a config or pass --params)
python run.py configs/narma.yaml

# hyperparameter search (5 independent TPE studies, 100 trials each)
python hpo.py configs/narma.yaml

# final evaluation on the held-out seeds, with the searched parameters
python evaluate.py configs/narma.yaml --params logs/narma-fegr/best_params.json --protocol nrmse

# closed-loop VPT instead of teacher-forced NRMSE
python evaluate.py configs/santafe.yaml --params logs/santafe-laser-fegr/best_params.json --protocol vpt
```

## Experiment matrix

Each arm is a flag, so five configs cover the paper:

```bash
# main comparison / one-factor ablation: 2 I/O x 2 scaling x 2 addition
python run.py configs/narma.yaml --io dense  --scaling ncs --addition full   # FEGR
python run.py configs/narma.yaml --io sparse --scaling sr  --addition single # PDNE baseline

# scalar hyperparameter sweep; defaults to the conventional [0.1, 1.5] range
python hpo.py configs/narma.yaml --scaling sr --rho-range 0.1,4

# memory sweeps
python run.py configs/narma.yaml --narma-order 15
python run.py configs/lorenz96.yaml --observed-dim 0,1,2

# static baselines (non-evolved, N=100, spectral-radius scaling)
python run.py configs/narma.yaml --mode dense         --no-evolve --init-size 100 --scaling sr
python run.py configs/narma.yaml --mode sparse_static --no-evolve --init-size 100 --init-density 0.0207 --scaling sr
python run.py configs/narma.yaml --mode block         --no-evolve --init-size 100

# larger reservoirs
python run.py configs/narma.yaml --max-size 200
```

## Protocols

Evolution and hyperparameter search always use the teacher-forced validation
NRMSE (the paper's `task_type: regression`). Only final evaluation switches to
closed-loop VPT:

- `--protocol nrmse` — teacher-forced test NRMSE (forecasting tasks).
- `--protocol vpt` — closed-loop rollout, VPT with threshold 0.4 (autonomous tasks).

`evaluate.py` takes the `best_params.json` written by `hpo.py`, rebuilds each
reservoir, evolves it with the selected hyperparameters, and scores held-out
seeds. Use `--hpo-seed` to evaluate one study and `--seeds` to change the
held-out seeds.

## Config

```yaml
data:        # task name, split lengths, optional order / n / observed_dim
reservoir:   # mode, init size/density, p_input/p_output, scaling, constant_input
experiment:  # seeds used inside the HPO objective
final_eval:  # held-out seeds
evolution:   # cycles, s_add, s_delete, max_size, yadav_addition
hpo:         # study name, hpo seeds, trials, search space
params:      # fixed hyperparameters for run.py
```

Everything omitted falls back to `utils/config.py`. The default search space is
the paper's Table I.

## Layout

```
core/traits.py          ESN base class, NRMSE/VPT task runner
core/evolution.py       greedy add/delete loop
core/reservoirs/        sparse (binary, evolvable), static sparse/dense/block
utils/                  config, datasets, loader, metrics, runner
configs/                one file per benchmark
data/                   Santa Fe Laser series
```

## Data

NARMA-10, Lorenz-63, Lorenz-96 and Mackey-Glass are generated deterministically
from a seed in `utils/datasets.py`. The Santa Fe Laser series is
`data/autonomous_santafe_laser.pkl`.

All series are z-score normalized with mean and variance estimated from the
training split only.
