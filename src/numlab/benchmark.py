from typing import Iterable
import numpy as np
from .metrics import SolverResult


def format_benchmark_table(results: Iterable[SolverResult]) -> str:
    rows = [
        "| Method | Converged | Iterations | Evals | Time (ms) | Peak Mem (KB) | Error |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        err = r.errors[-1] if getattr(r, "errors", None) else float("nan")
        err_str = "N/A" if np.isnan(err) else f"{err:.3e}"
        elapsed_ms = getattr(r, "elapsed_sec", 0.0) * 1e3
        mem_kb = getattr(r, "peak_mem_kb", 0.0)
        n_evals = getattr(r, "n_evals", 0)
        rows.append(
            f"| {r.method} | {r.converged} | {r.iterations} | {n_evals} | "
            f"{elapsed_ms:.3f} | {mem_kb:.1f} | {err_str} |"
        )
    return "\n".join(rows)