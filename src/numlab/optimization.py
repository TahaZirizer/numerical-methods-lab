from typing import Callable, Optional
import numpy as np

from .metrics import SolverResult, timed_call, validate_max_iter, validate_tolerance


def gradient_descent(
    grad_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lr: float = 0.05,
    tol: float = 1e-8,
    max_iter: int = 1000,
    f: Optional[Callable[[np.ndarray], float]] = None,
    exact_x: Optional[np.ndarray] = None,
) -> SolverResult:
    """Minimize a differentiable function using fixed-step gradient descent.

    Convergence is based on the gradient's Euclidean norm. ``errors`` stores
    distance to ``exact_x`` when provided, otherwise the gradient norm.
    Objective values, when requested, are stored separately.
    """
    x = np.asarray(x0, dtype=float).copy()
    if x.ndim != 1 or x.size == 0:
        raise ValueError("x0 must be a non-empty one-dimensional vector.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x0 must contain only finite values.")
    lr = float(lr)
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be a positive finite number.")
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)

    if exact_x is not None:
        exact_x = np.asarray(exact_x, dtype=float)
        if exact_x.shape != x.shape or not np.all(np.isfinite(exact_x)):
            raise ValueError(f"exact_x must be a finite vector with shape {x.shape}.")

    errors: list[float] = []
    objective_values: list[float] = []
    n_evals = 0
    converged = False
    reason = "maximum_iterations_reached"
    grad_norm = float("inf")

    def _run() -> int:
        nonlocal x, n_evals, converged, reason, grad_norm
        # max_iter counts parameter updates. Evaluate the final iterate too,
        # so the returned residual and error correspond to the returned x.
        for iteration in range(max_iter + 1):
            g = np.asarray(grad_f(x.copy()), dtype=float)
            n_evals += 1
            if g.shape != x.shape:
                raise ValueError(f"grad_f must return shape {x.shape}; received {g.shape}.")
            if not np.all(np.isfinite(g)):
                reason = "non_finite_gradient"
                break
            grad_norm = float(np.linalg.norm(g))
            errors.append(float(np.linalg.norm(x - exact_x)) if exact_x is not None else grad_norm)

            if f is not None:
                value = float(f(x.copy()))
                n_evals += 1
                if not np.isfinite(value):
                    reason = "non_finite_objective"
                    break
                objective_values.append(value)

            if grad_norm <= tol:
                converged, reason = True, "gradient_tolerance_reached"
                return iteration
            if iteration == max_iter:
                break

            x_next = x - lr * g
            if not np.all(np.isfinite(x_next)):
                reason = "non_finite_iterate"
                break
            x = x_next
        return min(max_iter, len(errors))

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method=f"Gradient Descent (lr={lr:g})", solution=x.copy(),
        iterations=iters, n_evals=n_evals, elapsed_sec=elapsed,
        errors=errors, converged=converged, termination_reason=reason,
        residual_norm=grad_norm, objective_values=objective_values,
    )
