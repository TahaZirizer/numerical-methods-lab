from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from numlab.ode_solvers import forward_euler, heun_method

FIG_DIR = Path("results/figures")


def run() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Decay ODE: dy/dt = -2y, y(0) = 1 -> exact y(t) = exp(-2t)
    f = lambda t, y: -2.0 * y
    exact = lambda t: np.exp(-2.0 * t)

    t_eu, y_eu, res_eu = forward_euler(f, 0.0, 4.0, [1.0], n_steps=40, exact_fn=exact)
    t_he, y_he, res_he = heun_method(f, 0.0, 4.0, [1.0], n_steps=40, exact_fn=exact)

    step_counts = [10, 20, 40, 80, 160]
    hs = [4.0 / n for n in step_counts]
    err_eu = [forward_euler(f, 0.0, 4.0, [1.0], n, exact_fn=exact)[2].errors[-1] for n in step_counts]
    err_he = [heun_method(f, 0.0, 4.0, [1.0], n, exact_fn=exact)[2].errors[-1] for n in step_counts]

    print("\n=== ODE Solver (t in [0, 4], N=40 steps) ===")
    for r in (res_eu, res_he):
        print(
            f"{r.method:22s} | final_err={r.errors[-1]:.3e} | evals={r.n_evals:3d} | "
            f"time={r.elapsed_sec * 1e3:.3f} ms"
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    t_fine = np.linspace(0.0, 4.0, 200)
    ax1.plot(t_fine, exact(t_fine), "k-", label="Exact exp(-2t)")
    ax1.plot(t_eu, y_eu[:, 0], "o--", markersize=4, label="Forward Euler (N=40)")
    ax1.plot(t_he, y_he[:, 0], "s-", markersize=4, label="Heun RK2 (N=40)")
    ax1.set_title("Solution Trajectory (N=40)")
    ax1.set_xlabel("t")
    ax1.set_ylabel("y(t)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.loglog(hs, err_eu, "o-", label="Forward Euler ~ O(h)")
    ax2.loglog(hs, err_he, "s-", label="Heun RK2 ~ O(h^2)")
    ax2.set_title("Global Error vs. Step Size h")
    ax2.set_xlabel("Step size h")
    ax2.set_ylabel("Final Error at t=4")
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "ode_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    run()