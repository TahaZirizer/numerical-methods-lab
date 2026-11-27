from typing import Callable, Optional
from .metrics import SolverResult, timed_call


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 200,
    exact_root: Optional[float] = None,
) -> SolverResult:
    fa = f(a)
    fb = f(b)
    n_evals = 2
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")

    errors = []
    mid = a
    converged = False

    def _run() -> int:
        nonlocal a, b, fa, fb, mid, n_evals, converged
        for k in range(1, max_iter + 1):
            mid = 0.5 * (a + b)
            fmid = f(mid)
            n_evals += 1

            err = abs(mid - exact_root) if exact_root is not None else 0.5 * (b - a)
            errors.append(err)

            if abs(fmid) == 0.0 or 0.5 * (b - a) < tol:
                converged = True
                return k

            if fa * fmid < 0:
                b, fb = mid, fmid
            else:
                a, fa = mid, fmid
        return max_iter

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method="Bisection",
        solution=mid,
        iterations=iters,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        errors=errors,
        converged=converged,
    )


def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 100,
    exact_root: Optional[float] = None,
) -> SolverResult:
    x = float(x0)
    n_evals = 0
    errors = []
    converged = False

    def _run() -> int:
        nonlocal x, n_evals, converged
        for k in range(1, max_iter + 1):
            fx = f(x)
            dfx = df(x)
            n_evals += 2
            if dfx == 0.0:
                raise ZeroDivisionError("Derivative became zero during Newton-Raphson.")

            step = fx / dfx
            x_next = x - step
            err = abs(x_next - exact_root) if exact_root is not None else abs(step)
            errors.append(err)

            x = x_next
            if abs(step) < tol or abs(fx) < tol:
                converged = True
                return k
        return max_iter

    iters, elapsed = timed_call(_run)
    return SolverResult(
        method="Newton-Raphson",
        solution=x,
        iterations=iters,
        n_evals=n_evals,
        elapsed_sec=elapsed,
        errors=errors,
        converged=converged,
    )