"""Benchmark generators used in the paper.

NARMA-10 and Lorenz-63 are forecasting tasks; Lorenz-96, Mackey-Glass and the
Santa Fe Laser (loaded from data/) are autonomous-generation tasks.
"""

import numpy as np


def _rk4_step(f, state, dt):
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def generate_lorenz63(
    seed: int,
    length: int = 25000,
    dt: float = 0.05,
    n_discard: int = 5000,
    observed_dim: int | list[int] | None = None,
) -> dict:
    """Lorenz-63. RK4 at dt=0.05; one Lyapunov time is ~22 steps.

    `observed_dim` exposes only the selected state variables (0=x, 1=y, 2=z);
    the full 3D system is still integrated.
    """
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
    rng = np.random.default_rng(seed)

    def f(s):
        x, y, z = s
        return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

    total = n_discard + length
    traj = np.empty((total, 3))
    traj[0] = rng.uniform(-15, 15, 3)
    for t in range(total - 1):
        traj[t + 1] = _rk4_step(f, traj[t], dt)

    data = traj[n_discard:].copy()
    if observed_dim is not None:
        observed_dim = [observed_dim] if isinstance(observed_dim, int) else observed_dim
        data = data[:, observed_dim]
    return {"u": data, "data": data}


def generate_lorenz96(
    seed: int,
    length: int = 25000,
    n: int = 8,
    dt: float = 0.05,
    F: float = 8.0,
    n_discard: int = 2000,
    observed_dim: int | list[int] | None = None,
) -> dict:
    """Lorenz-96 with N variables and periodic boundaries (L8/F=8 by default).

    `observed_dim` exposes only the selected variables as inputs.
    """
    rng = np.random.default_rng(seed)

    def f(x):
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F

    total = n_discard + length
    traj = np.empty((total, n))
    traj[0] = F + rng.uniform(-0.01, 0.01, n)
    for t in range(total - 1):
        traj[t + 1] = _rk4_step(f, traj[t], dt)

    data = traj[n_discard:].copy()
    if observed_dim is not None:
        observed_dim = [observed_dim] if isinstance(observed_dim, int) else observed_dim
        data = data[:, observed_dim]
    return {"u": data, "data": data}


def generate_narma(seed: int, length: int = 10000, order: int = 10) -> dict:
    """NARMA-N benchmark.

    y[t+1] = 0.3 y[t] + 0.05 y[t] sum(y[t-N+1..t])
             + 1.5 u[t-N+1] u[t] + 0.1,   u ~ Uniform(0, 0.5)
    """
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, length)
    y = np.zeros(length)

    for t in range(order, length - 1):
        value = (
            0.3 * y[t]
            + 0.05 * y[t] * np.sum(y[t - order + 1 : t + 1])
            + 1.5 * u[t - order + 1] * u[t]
            + 0.1
        )
        y[t + 1] = np.tanh(value) if order > 10 else value

    return {"u": u, "data": y}


def generate_mackey_glass(
    seed: int,
    length: int = 25000,
    tau: int = 17,
    n_discard: int = 5000,
) -> dict:
    """Mackey-Glass DDE, Euler-discretised at dt=1 (integer delay = tau steps)."""
    beta, gamma, n = 0.2, 0.1, 10
    rng = np.random.default_rng(seed)

    total = n_discard + length
    x = np.empty(total + tau)
    x[:tau] = 1.2 + rng.uniform(-0.1, 0.1, tau)
    for t in range(tau, total + tau):
        x_tau = x[t - tau]
        x[t] = x[t - 1] + beta * x_tau / (1.0 + x_tau**n) - gamma * x[t - 1]

    mg = x[tau + n_discard : tau + n_discard + length].copy()
    return {"u": mg, "data": mg}
