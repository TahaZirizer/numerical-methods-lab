from typing import Callable, Optional
import numpy as np

from .metrics import SolverResult, timed_call, validate_max_iter, validate_tolerance


def _finite_scalar(value: float, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar.") from exc
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def bisection(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    max_iter: int = 200,
    exact_root: Optional[float] = None,
) -> SolverResult:
    """Find a root in [a, b] using the bisection method.

    The interval endpoints must bracket a root. The reported error without
    ``exact_root`` is the current half-width, an upper bound on midpoint error.
    """
    a = _finite_scalar(a, "a")
    b = _finite_scalar(b, "b")
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)
    if not a < b:
        raise ValueError("The interval must satisfy a < b.")
    if exact_root is not None:
        exact_root = _finite_scalar(exact_root, "exact_root")

    fa = _finite_scalar(f(a), "f(a)")
    fb = _finite_scalar(f(b), "f(b)")
    n_evals = 2

    if fa == 0.0:
        return SolverResult("Bisection", a, 0, n_evals, 0.0, [0.0], True,
                            "left_endpoint_is_root", 0.0)
    if fb == 0.0:
        return SolverResult("Bisection", b, 0, n_evals, 0.0, [0.0], True,
                            "right_endpoint_is_root", 0.0)
    if np.signbit(fa) == np.signbit(fb):
        raise ValueError("f(a) and f(b) must have opposite signs or one endpoint must be a root.")

    errors: list[float] = []
    mid = a + 0.5 * (b - a)
    converged = False
    reason = "maximum_iterations_reached"
    residual = float("inf")

    def _run() -> int:
        nonlocal a, b, fa, fb, mid, n_evals, converged, reason, residual
        for k in range(1, max_iter + 1):
            mid = a + 0.5 * (b - a)
            fmid = _finite_scalar(f(mid), "f(mid)")
            n_evals += 1
            residual = abs(fmid)
            half_width = 0.5 * (b - a)
            errors.append(abs(mid - exact_root) if exact_root is not None else half_width)

            if fmid == 0.0:
                converged, reason = True, "exact_midpoint_root"
                return k
            if half_width <= tol:
                converged, reason = True, "interval_tolerance_reached"
                return k

            if np.signbit(fa) != np.signbit(fmid):
                b, fb = mid, fmid
            else:
                a, fa = mid, fmid
        return max_iter

    iters, elapsed = timed_call(_run)
    return SolverResult("Bisection", mid, iters, n_evals, elapsed, errors,
                        converged, reason, residual)


def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-10,
    max_iter: int = 100,
    exact_root: Optional[float] = None,
) -> SolverResult:
    """Find a root using Newton-Raphson with finite-value and stagnation checks."""
    x = _finite_scalar(x0, "x0")
    tol = validate_tolerance(tol)
    max_iter = validate_max_iter(max_iter)
    if exact_root is not None:
        exact_root = _finite_scalar(exact_root, "exact_root")

    n_evals = 0
    errors: list[float] = []
    converged = False
    reason = "maximum_iterations_reached"
    residual = float("inf")

    def _run() -> int:
        nonlocal x, n_evals, converged, reason, residual
        for k in range(1, max_iter + 1):
            fx = _finite_scalar(f(x), "f(x)")
            dfx = _finite_scalar(df(x), "df(x)")
            n_evals += 2
            residual = abs(fx)
            if residual <= tol:
                converged, reason = True, "function_tolerance_reached"
                errors.append(abs(x - exact_root) if exact_root is not None else residual)
                return k - 1
            if dfx == 0.0:
                reason = "zero_derivative"
                raise ZeroDivisionError("Derivative is zero; Newton-Raphson cannot continue.")

            step = fx / dfx
            if not np.isfinite(step):
                reason = "non_finite_step"
                break
            x_next = x - step
            if not np.isfinite(x_next):
                reason = "non_finite_iterate"
                break
            errors.append(abs(x_next - exact_root) if exact_root is not None else abs(step))
            x = float(x_next)

            # A small step alone can indicate stagnation. Require a reasonably
            # small residual as well before declaring convergence.
            if abs(step) <= tol * max(1.0, abs(x)) and residual <= np.sqrt(tol):
                converged, reason = True, "step_and_residual_tolerances_reached"
                return k
        return k

    iters, elapsed = timed_call(_run)
    return SolverResult("Newton-Raphson", x, iters, n_evals, elapsed, errors,
                        converged, reason, residual)
