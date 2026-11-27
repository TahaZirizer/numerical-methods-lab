from typing import Optional
import numpy as np
from .metrics import SolverResult, timed_call


def jacobi_solve(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-8,
    max_iter: int = 500,
    exact_x: Optional[np.ndarray] = None,
) -> SolverResult:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = b.shape[0]
    diag = np.diag(A)
    if np.any(diag == 0.0):
        raise ValueError("Diagonal entries of A must be non-zero for Jacobi iteration.")

    off_diag = A - np.diagflat(diag)
    x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
    errors = []
    n_evals = 0
    converged = False

    def _run() -> int:
        nonlocal x, n_evals, converged
        for k in range(1, max_iter + 1):
            x_next = (b - off_diag @ x) / diag
            n_evals += 1
            diff = float(np.linalg.norm(x_next - x, ord=np.inf))
            err = float(np.linalg.norm(x_next - exact_x, ord=2)) if exact_x is not None else diff
            errors.append(err)
            x = x_next
            if diff < tol:
                converged = True
                return k
        return max_iter

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method="Jacobi Iteration",
        solution=x,
        iterations=iters,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        errors=errors,
        converged=converged,
    )