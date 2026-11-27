from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from numlab.optimization import gradient_descent

FIG_DIR = Path("results/figures")


def run() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Quadratic f(x) = 0.5 * (x1^2 + 10 * x2^2) -> minimum at (0, 0)
    grad_f = lambda x: np.array([x[0], 10.0 * x[1]], dtype=float)
    x0 = np.array([5.0, 5.0], dtype=float)
    exact_x = np.array([0.0, 0.0], dtype=float)

    print("\n=== Gradient Descent Learning Rate Comparison ===")
    plt.figure(figsize=(7, 4.5))
    for lr in [0.02, 0.12, 0.22]:
        res = gradient_descent(grad_f, x0=x0, lr=lr, tol=1e-8, max_iter=200, exact_x=exact_x)
        print(
            f"lr={lr:4.2f} | converged={str(res.converged):5s} | iters={res.iterations:3d} | "
            f"final_err={res.errors[-1]:.3e} | time={res.elapsed_sec * 1e3:.3f} ms"
        )
        plt.semilogy(range(1, len(res.errors) + 1), res.errors, label=f"lr={lr}")

    plt.xlabel("Iteration")
    plt.ylabel("Error ||x_k - x*||_2")
    plt.title("Gradient Descent Step-Size Sensitivity")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "gd_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    run()