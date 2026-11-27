from dataclasses import dataclass
from typing import Callable, List
import numpy as np


@dataclass
class SweepResult:
    grid: np.ndarray
    errors: List[float]


def machine_precision_info(dtype=np.float64) -> dict:
    dtype = np.dtype(dtype)
    if dtype.kind != "f":
        raise TypeError("dtype must be a floating-point type.")
    eps = float(np.finfo(dtype).eps)
    one = np.array(1.0, dtype=dtype)
    return {
        "dtype": str(dtype),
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
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("x must be finite.")
    exponents = list(exponents)
    if not exponents:
        raise ValueError("exponents must contain at least one integer.")
    hs = [10.0 ** int(k) for k in exponents]
    exact_val = float(exact_df(x))
    if not np.isfinite(exact_val):
        raise ValueError("exact_df(x) must be finite.")
    fx = float(f(x))
    if not np.isfinite(fx):
        raise ValueError("f(x) must be finite.")
    errs = []
    for h in hs:
        shifted = float(f(x + h))
        if not np.isfinite(shifted):
            raise ValueError("f(x + h) must be finite for every step size.")
        errs.append(float(abs((shifted - fx) / h - exact_val)))
    return SweepResult(grid=np.asarray(hs, dtype=float), errors=errs)


def catastrophic_cancellation_demo(
    a: float = 1.0,
    exponents: range = range(-2, -17, -1),
) -> dict:
    a = float(a)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("a must be a positive finite number.")
    exponents = list(exponents)
    if not exponents:
        raise ValueError("exponents must contain at least one integer.")
    xs = [10.0 ** int(k) for k in exponents]
    naive_err, stable_err = [], []
    for x in xs:
        # longdouble is a platform-dependent reference approximation, not an
        # arbitrary-precision guarantee; this limitation is documented.
        ref = float(np.sqrt(np.longdouble(a) + np.longdouble(x)) - np.sqrt(np.longdouble(a)))
        naive = float(np.sqrt(a + x) - np.sqrt(a))
        stable = float(x / (np.sqrt(a + x) + np.sqrt(a)))
        naive_err.append(abs(naive - ref))
        stable_err.append(abs(stable - ref))
    return {
        "x": np.asarray(xs, dtype=float),
        "naive_error": np.asarray(naive_err, dtype=float),
        "stable_error": np.asarray(stable_err, dtype=float),
    }
