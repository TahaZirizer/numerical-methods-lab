from typing import Iterable
import numpy as np

from .metrics import SolverResult


def format_benchmark_table(results: Iterable[SolverResult]) -> str:
    """Format measured solver metrics without inventing unavailable memory data."""
    rows = [
        "| Method | Converged | Iterations | Evals | Time (ms) | Residual | Final error |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for result in results:
        error = result.errors[-1] if result.errors else float("nan")
        error_text = "N/A" if not np.isfinite(error) else f"{error:.3e}"
        residual = result.residual_norm
        residual_text = "N/A" if residual is None or not np.isfinite(residual) else f"{residual:.3e}"
        rows.append(
            f"| {result.method} | {result.converged} | {result.iterations} | "
            f"{result.n_evals} | {result.elapsed_sec * 1e3:.3f} | "
            f"{residual_text} | {error_text} |"
        )
    return "\n".join(rows)
