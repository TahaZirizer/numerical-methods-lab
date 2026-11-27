from pathlib import Path
import matplotlib.pyplot as plt
from numlab.root_finding import bisection, newton_raphson

FIG_DIR = Path("results/figures")


def run() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f = lambda x: x**3 - 2.0 * x - 5.0
    df = lambda x: 3.0 * x**2 - 2.0

    ref = newton_raphson(f, df, x0=2.1, tol=1e-15, max_iter=50).solution
    res_bi = bisection(f, 2.0, 3.0, tol=1e-12, max_iter=100, exact_root=ref)
    res_nr = newton_raphson(f, df, x0=2.5, tol=1e-12, max_iter=100, exact_root=ref)

    print("\n=== Root Finding: x^3 - 2x - 5 = 0 ===")
    for r in (res_bi, res_nr):
        print(
            f"{r.method:16s} | root={r.solution:.12f} | iters={r.iterations:2d} | "
            f"evals={r.n_evals:2d} | time={r.elapsed_sec * 1e3:.3f} ms"
        )

    plt.figure(figsize=(7, 4.5))
    plt.semilogy(range(1, len(res_bi.errors) + 1), res_bi.errors, "o-", label="Bisection (Linear)")
    plt.semilogy(range(1, len(res_nr.errors) + 1), res_nr.errors, "s-", label="Newton-Raphson (Quadratic)")
    plt.xlabel("Iteration")
    plt.ylabel("Absolute Error |x_k - x*|")
    plt.title("Bisection vs. Newton-Raphson Convergence")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roots_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    run()