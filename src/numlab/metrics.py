from dataclasses import dataclass, field
import time
from typing import Callable, List, Tuple
import numpy as np


@dataclass
class SolverResult:
    method: str
    solution: np.ndarray | float
    iterations: int
    n_evals: int
    elapsed_sec: float
    errors: List[float] = field(default_factory=list)
    converged: bool = False


def timed_call(fn: Callable, *args, **kwargs) -> Tuple[object, float]:
    start = time.perf_counter()
    output = fn(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return output, elapsed


def estimated_convergence_order(errors: List[float]) -> List[float]:
    """Estimate empirical convergence order p_k = log(e_{k+1}/e_k) / log(e_k/e_{k-1})."""
    orders: List[float] = []
    for k in range(1, len(errors) - 1):
        e_prev, e_curr, e_next = errors[k - 1], errors[k], errors[k + 1]
        if e_prev > 0 and e_curr > 0 and e_next > 0:
            denom = np.log(e_curr / e_prev)
            if abs(denom) > 1e-15:
                orders.append(float(np.log(e_next / e_curr) / denom))
    return orders