from typing import Callable, Optional, Tuple
import numpy as np
from .metrics import SolverResult, timed_call


def forward_euler(
    f: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    n_steps: int,
    exact_fn: Optional[Callable[[float], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, SolverResult]:
    t_grid = np.linspace(t0, t1, n_steps + 1)
    h = (t1 - t0) / n_steps
    y0_arr = np.asarray(y0, dtype=float)
    ys = np.zeros((n_steps + 1, y0_arr.size), dtype=float)
    ys[0] = y0_arr
    n_evals = 0
    errors = []

    def _run() -> int:
        nonlocal n_evals
        for i in range(n_steps):
            dy = np.asarray(f(t_grid[i], ys[i]), dtype=float)
            n_evals += 1
            ys[i + 1] = ys[i] + h * dy
            if exact_fn is not None:
                err = float(
                    np.linalg.norm(ys[i + 1] - np.asarray(exact_fn(t_grid[i + 1]), dtype=float))
                )
                errors.append(err)
        return n_steps

    iters, elapsed = timed_call(_run)
    return (
        t_grid,
        ys,
        SolverResult(
            method=f"Forward Euler (h={h:.4g})",
            solution=ys[-1],
            iterations=iters,
            n_evals=n_evals,
            elapsed_sec=elapsed,
            errors=errors,
            converged=True,
        ),
    )


def heun_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    n_steps: int,
    exact_fn: Optional[Callable[[float], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, SolverResult]:
    """Second-order explicit Runge-Kutta (Heun / improved Euler) method."""
    t_grid = np.linspace(t0, t1, n_steps + 1)
    h = (t1 - t0) / n_steps
    y0_arr = np.asarray(y0, dtype=float)
    ys = np.zeros((n_steps + 1, y0_arr.size), dtype=float)
    ys[0] = y0_arr
    n_evals = 0
    errors = []

    def _run() -> int:
        nonlocal n_evals
        for i in range(n_steps):
            k1 = np.asarray(f(t_grid[i], ys[i]), dtype=float)
            k2 = np.asarray(f(t_grid[i + 1], ys[i] + h * k1), dtype=float)
            n_evals += 2
            ys[i + 1] = ys[i] + 0.5 * h * (k1 + k2)
            if exact_fn is not None:
                err = float(
                    np.linalg.norm(ys[i + 1] - np.asarray(exact_fn(t_grid[i + 1]), dtype=float))
                )
                errors.append(err)
        return n_steps

    iters, elapsed = timed_call(_run)
    return (
        t_grid,
        ys,
        SolverResult(
            method=f"Heun RK2 (h={h:.4g})",
            solution=ys[-1],
            iterations=iters,
            n_evals=n_evals,
            elapsed_sec=elapsed,
            errors=errors,
            converged=True,
        ),
    )