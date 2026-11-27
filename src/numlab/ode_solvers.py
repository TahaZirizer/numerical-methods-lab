from typing import Callable, Optional, Tuple
import numpy as np

from .metrics import SolverResult, timed_call


def _prepare_problem(t0: float, t1: float, y0: np.ndarray, n_steps: int):
    t0, t1 = float(t0), float(t1)
    if not np.isfinite(t0) or not np.isfinite(t1):
        raise ValueError("t0 and t1 must be finite.")
    if t0 == t1:
        raise ValueError("t0 and t1 must be different.")
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer.")
    n_steps = int(n_steps)
    y = np.asarray(y0, dtype=float)
    if y.ndim != 1 or y.size == 0:
        raise ValueError("y0 must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y0 must contain only finite values.")
    return t0, t1, y.copy(), n_steps


def _evaluate_rhs(f, t: float, y: np.ndarray) -> np.ndarray:
    value = np.asarray(f(float(t), y.copy()), dtype=float)
    if y.shape == (1,) and value.ndim == 0:
        value = value.reshape(1)
    if value.shape != y.shape:
        raise ValueError(f"The derivative must have shape {y.shape}; received {value.shape}.")
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("The derivative returned NaN or infinity.")
    return value


def _evaluate_exact(exact_fn, t: float, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(exact_fn(float(t)), dtype=float)
    # A scalar exact solution is a convenient and common representation for
    # a one-component state vector.
    if shape == (1,) and value.ndim == 0:
        value = value.reshape(1)
    if value.shape != shape:
        raise ValueError(f"exact_fn must return shape {shape}; received {value.shape}.")
    if not np.all(np.isfinite(value)):
        raise FloatingPointError("exact_fn returned NaN or infinity.")
    return value


def forward_euler(
    f: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    n_steps: int,
    exact_fn: Optional[Callable[[float], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, SolverResult]:
    """Integrate an IVP with the explicit forward Euler method.

    This is a fixed-step method: successful completion is not itself a proof
    of convergence. If ``exact_fn`` is supplied, pointwise errors are recorded.
    """
    t0, t1, y_initial, n_steps = _prepare_problem(t0, t1, y0, n_steps)
    t_grid = np.linspace(t0, t1, n_steps + 1)
    h = (t1 - t0) / n_steps
    ys = np.zeros((n_steps + 1, y_initial.size), dtype=float)
    ys[0] = y_initial
    n_evals = 0
    errors: list[float] = []

    def _run() -> int:
        nonlocal n_evals
        for i in range(n_steps):
            dy = _evaluate_rhs(f, t_grid[i], ys[i])
            n_evals += 1
            next_y = ys[i] + h * dy
            if not np.all(np.isfinite(next_y)):
                raise FloatingPointError(f"Euler solution became non-finite at step {i + 1}.")
            ys[i + 1] = next_y
            if exact_fn is not None:
                exact = _evaluate_exact(exact_fn, t_grid[i + 1], ys[i + 1].shape)
                errors.append(float(np.linalg.norm(ys[i + 1] - exact)))
        return n_steps

    iters, elapsed = timed_call(_run)
    reason = "fixed_step_integration_completed; convergence_not_assessed"
    return t_grid, ys, SolverResult(
        method=f"Forward Euler (h={h:.4g})", solution=ys[-1].copy(),
        iterations=iters, n_evals=n_evals, elapsed_sec=elapsed, errors=errors,
        converged=False, termination_reason=reason,
        residual_norm=errors[-1] if errors else None,
    )


def heun_method(
    f: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    n_steps: int,
    exact_fn: Optional[Callable[[float], np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, SolverResult]:
    """Integrate an IVP with Heun's second-order explicit Runge-Kutta method."""
    t0, t1, y_initial, n_steps = _prepare_problem(t0, t1, y0, n_steps)
    t_grid = np.linspace(t0, t1, n_steps + 1)
    h = (t1 - t0) / n_steps
    ys = np.zeros((n_steps + 1, y_initial.size), dtype=float)
    ys[0] = y_initial
    n_evals = 0
    errors: list[float] = []

    def _run() -> int:
        nonlocal n_evals
        for i in range(n_steps):
            k1 = _evaluate_rhs(f, t_grid[i], ys[i])
            predictor = ys[i] + h * k1
            if not np.all(np.isfinite(predictor)):
                raise FloatingPointError(f"Heun predictor became non-finite at step {i + 1}.")
            k2 = _evaluate_rhs(f, t_grid[i + 1], predictor)
            n_evals += 2
            next_y = ys[i] + 0.5 * h * (k1 + k2)
            if not np.all(np.isfinite(next_y)):
                raise FloatingPointError(f"Heun solution became non-finite at step {i + 1}.")
            ys[i + 1] = next_y
            if exact_fn is not None:
                exact = _evaluate_exact(exact_fn, t_grid[i + 1], ys[i + 1].shape)
                errors.append(float(np.linalg.norm(ys[i + 1] - exact)))
        return n_steps

    iters, elapsed = timed_call(_run)
    reason = "fixed_step_integration_completed; convergence_not_assessed"
    return t_grid, ys, SolverResult(
        method=f"Heun RK2 (h={h:.4g})", solution=ys[-1].copy(),
        iterations=iters, n_evals=n_evals, elapsed_sec=elapsed, errors=errors,
        converged=False, termination_reason=reason,
        residual_norm=errors[-1] if errors else None,
    )
