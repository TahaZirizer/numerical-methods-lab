from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from numlab.linear_systems import jacobi_solve

FIG_DIR = Path("results/figures")


def make_1d_poisson(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Tridiagonal system from -u'' = f on (0, 1) with u(0)=u(1)=0
    h = 1.0 / (n + 1)
    A = (2.0 * np.eye(n) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / (h**2)
    exact_x = np.ones(n)
    b = A @ exact_x
    return A, b, exact_x


def run() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4.5))
    print("\n=== Jacobi Iteration on 1D Poisson System ===")
    for n in [10, 20, 40]:
        A, b, exact_x = make_1d_poisson(n)
        res = jacobi_solve(A, b, tol=1e-8, max_iter=10000, exact_x=exact_x)
        print(
            f"n={n:2d} | converged={str(res.converged):5s} | iters={res.iterations:4d} | "
            f"final_err={res.errors[-1]:.3e} | time={res.elapsed_sec * 1e3:.3f} ms"
        )
        plt.semilogy(range(1, len(res.errors) + 1), res.errors, label=f"Grid n={n}")

    plt.xlabel("Iteration")
    plt.ylabel("L2 Error ||x_k - x*||_2")
    plt.title("Jacobi Iteration Convergence by Grid Size")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "jacobi_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    run()