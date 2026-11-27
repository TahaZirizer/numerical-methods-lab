from typing import Optional
import numpy as np

from .metrics import SolverResult, timed_call, validate_max_iter, validate_tolerance


def jacobi_solve(
    A: np.ndarray,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-8,
    max_iter: int = 500,
    exact_x: Optional[np.ndarray] = None,
) -> SolverResult:
    """Solve A x = b using Jacobi iteration.

    Convergence is assessed using the infinity norm of the residual b - A x,
    rather than only the change between consecutive iterates.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)

    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix.")
    n = A.shape[0]
    if b.shape != (n,):
        raise ValueError(f"b must be a one-dimensional vector of shape ({n},).")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must contain only finite values.")

    diag = np.diag(A)
    if np.any(diag == 0.0):
        raise ValueError("Diagonal entries of A must be non-zero for Jacobi iteration.")
    off_diag = A - np.diag(diag)

    if x0 is None:
        x = np.zeros(n, dtype=float)
    else:
        x = np.asarray(x0, dtype=float).copy()
        if x.shape != (n,):
            raise ValueError(f"x0 must have shape ({n},).")
        if not np.all(np.isfinite(x)):
            raise ValueError("x0 must contain only finite values.")

    if exact_x is not None:
        exact_x = np.asarray(exact_x, dtype=float)
        if exact_x.shape != (n,) or not np.all(np.isfinite(exact_x)):
            raise ValueError(f"exact_x must be a finite vector of shape ({n},).")

    errors: list[float] = []
    n_evals = 0
    converged = False
    reason = "maximum_iterations_reached"
    residual_norm = float(np.linalg.norm(b - A @ x, ord=np.inf))
    errors.append(float(np.linalg.norm(x - exact_x)) if exact_x is not None else residual_norm)

    def _run() -> int:
        nonlocal x, n_evals, converged, reason, residual_norm
        if residual_norm <= tol:
            converged, reason = True, "initial_guess_satisfies_residual_tolerance"
            return 0
        for k in range(1, max_iter + 1):
            x_next = (b - off_diag @ x) / diag
            n_evals += 1
            if not np.all(np.isfinite(x_next)):
                reason = "non_finite_iterate"
                break
            x = x_next
            residual_norm = float(np.linalg.norm(b - A @ x, ord=np.inf))
            errors.append(float(np.linalg.norm(x - exact_x)) if exact_x is not None else residual_norm)
            if residual_norm <= tol:
                converged, reason = True, "residual_tolerance_reached"
                return k
        return k if n_evals else 0

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method="Jacobi Iteration", solution=x.copy(), iterations=iters,
        n_evals=n_evals, elapsed_sec=elapsed, errors=errors,
        converged=converged, termination_reason=reason,
        residual_norm=residual_norm,
    )
