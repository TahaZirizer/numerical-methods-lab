from dataclasses import dataclass, field
import time
from typing import Callable, List, Tuple

import numpy as np


@dataclass
class SolverResult:
    """Common result returned by numerical algorithms.

    ``converged`` is True only when the algorithm's documented stopping
    criterion was met. Fixed-step ODE solvers do not estimate convergence;
    their ``termination_reason`` therefore says that integration completed
    and convergence was not assessed.
    """

    method: str
    solution: np.ndarray | float
    iterations: int
    n_evals: int
    elapsed_sec: float
    errors: List[float] = field(default_factory=list)
    converged: bool = False
    termination_reason: str = "not_converged"
    residual_norm: float | None = None
    objective_values: List[float] = field(default_factory=list)


def timed_call(fn: Callable, *args, **kwargs) -> Tuple[object, float]:
    start = time.perf_counter()
    output = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return output, elapsed


def validate_tolerance(tol: float) -> float:
    """Return a positive finite tolerance or raise ValueError."""
    value = float(tol)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("tol must be a positive finite number.")
    return value


def validate_max_iter(max_iter: int) -> int:
    """Return a positive integer iteration limit or raise ValueError."""
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
        raise ValueError("max_iter must be a positive integer.")
    if max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    return int(max_iter)


def estimated_convergence_order(errors: List[float]) -> List[float]:
    """Estimate empirical order p from three consecutive positive errors."""
    orders: List[float] = []
    for k in range(1, len(errors) - 1):
        e_prev, e_curr, e_next = errors[k - 1], errors[k], errors[k + 1]
        if e_prev > 0 and e_curr > 0 and e_next > 0:
            denom = np.log(e_curr / e_prev)
            if np.isfinite(denom) and abs(denom) > 1e-15:
                value = np.log(e_next / e_curr) / denom
                if np.isfinite(value):
                    orders.append(float(value))
    return orders
