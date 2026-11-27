from typing import Callable, Optional
import numpy as np
from .metrics import SolverResult, timed_call


def gradient_descent(
    grad_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lr: float = 0.05,
    tol: float = 1e-8,
    max_iter: int = 1000,
    f: Optional[Callable[[np.ndarray], float]] = None,
    exact_x: Optional[np.ndarray] = None,
) -> SolverResult:
    x = np.asarray(x0, dtype=float).copy()
    errors = []
    n_evals = 0
    converged = False

    def _run() -> int:
        nonlocal x, n_evals, converged
        for k in range(1, max_iter + 1):
            g = np.asarray(grad_f(x), dtype=float)
            n_evals += 1
            grad_norm = float(np.linalg.norm(g))

            if exact_x is not None:
                errors.append(float(np.linalg.norm(x - exact_x)))
            elif f is not None:
                errors.append(float(f(x)))
                n_evals += 1
            else:
                errors.append(grad_norm)

            if grad_norm < tol:
                converged = True
                return k
            x = x - lr * g
        return max_iter

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method=f"Gradient Descent (lr={lr})",
        solution=x,
        iterations=iters,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        errors=errors,
        converged=converged,
    )