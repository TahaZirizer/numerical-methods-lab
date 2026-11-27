from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from numlab.floating_point import (
    catastrophic_cancellation_demo,
    finite_difference_sweep,
    machine_precision_info,
)

FIG_DIR = Path("results/figures")


def run() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    info = machine_precision_info(np.float64)
    print(
        f"\n=== Floating-Point Precision Lab ({info['dtype']}) ===\n"
        f"eps={info['machine_epsilon']:.3e} | (1+eps)-1={info['one_plus_eps_minus_one']:.3e} | "
        f"(1+0.5*eps)-1={info['one_plus_half_eps_minus_one']:.3e}"
    )

    sweep = finite_difference_sweep(np.sin, np.cos, x=1.0)
    canc = catastrophic_cancellation_demo(a=1.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.loglog(sweep.grid, sweep.errors, "o-", label="|D+ sin(1) - cos(1)|")
    ax1.set_title("Finite-Diff Error: Truncation vs. Rounding")
    ax1.set_xlabel("Step h")
    ax1.set_ylabel("Absolute Error")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.loglog(canc["x"], canc["naive_error"], "o-", label="Naive: sqrt(1+x) - sqrt(1)")
    ax2.loglog(canc["x"], canc["stable_error"], "s-", label="Stable: x / (sqrt(1+x) + sqrt(1))")
    ax2.set_title("Catastrophic Cancellation as x -> 0")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Error vs. Reference")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fp_precision.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    run()