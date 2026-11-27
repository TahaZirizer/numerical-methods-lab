from dataclasses import dataclass
from typing import Callable, List
import numpy as np


@dataclass
class SweepResult:
    grid: np.ndarray
    errors: List[float]


def machine_precision_info(dtype=np.float64) -> dict:
    eps = float(np.finfo(dtype).eps)
    one = np.array(1.0, dtype=dtype)
    return {
        "dtype": str(np.dtype(dtype)),
        "machine_epsilon": eps,
        "one_plus_eps_minus_one": float((one + eps) - one),
        "one_plus_half_eps_minus_one": float((one + 0.5 * eps) - one),
    }


def finite_difference_sweep(
    f: Callable[[float], float],
    exact_df: Callable[[float], float],
    x: float,
    exponents: range = range(-1, -17, -1),
) -> SweepResult:
    hs = [10.0 ** k for k in exponents]
    exact_val = exact_df(x)
    errs = [float(abs((f(x + h) - f(x)) / h - exact_val)) for h in hs]
    return SweepResult(grid=np.array(hs, dtype=float), errors=errs)


def catastrophic_cancellation_demo(a: float = 1.0, exponents: range = range(-2, -17, -1)) -> dict:
    xs = [10.0 ** k for k in exponents]
    naive_err, stable_err = [], []
    for x in xs:
        ref = float(np.sqrt(np.longdouble(a) + np.longdouble(x)) - np.sqrt(np.longdouble(a)))
        naive = float(np.sqrt(a + x) - np.sqrt(a))
        stable = float(x / (np.sqrt(a + x) + np.sqrt(a)))
        naive_err.append(abs(naive - ref))
        stable_err.append(abs(stable - ref))
    return {
        "x": np.array(xs, dtype=float),
        "naive_error": np.array(naive_err, dtype=float),
        "stable_error": np.array(stable_err, dtype=float),
    }