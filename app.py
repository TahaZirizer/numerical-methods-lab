import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from numlab.floating_point import (
    catastrophic_cancellation_demo,
    finite_difference_sweep,
    machine_precision_info,
)
from numlab.linear_systems import jacobi_solve
from numlab.ode_solvers import forward_euler, heun_method
from numlab.optimization import gradient_descent
from numlab.root_finding import bisection, newton_raphson

st.set_page_config(page_title="Numerical Methods Laboratory", layout="wide")
st.title("Numerical Methods Laboratory")
st.caption(
    "An experimental scientific computing toolkit for implementing, benchmarking, and analysing classical numerical algorithms."
)

choice = st.sidebar.selectbox(
    "Choose Experiment",
    ["Root Finding", "ODE Solvers", "Jacobi Iteration", "Gradient Descent", "Floating-Point Precision"],
)

if choice == "Root Finding":
    tol = st.sidebar.select_slider("Tolerance", [1e-4, 1e-6, 1e-8, 1e-10, 1e-12], value=1e-10)
    x0 = st.sidebar.slider("Newton x0", 1.0, 4.0, 2.5, 0.1)
    f = lambda x: x**3 - 2.0 * x - 5.0
    df = lambda x: 3.0 * x**2 - 2.0
    ref = newton_raphson(f, df, x0=2.1, tol=1e-15, max_iter=50).solution
    b = bisection(f, 2.0, 3.0, tol=tol, exact_root=ref)
    n = newton_raphson(f, df, x0=x0, tol=tol, exact_root=ref)

    c1, c2 = st.columns(2)
    c1.metric("Bisection (iters / evals)", f"{b.iterations} / {b.n_evals}")
    c2.metric("Newton-Raphson (iters / evals)", f"{n.iterations} / {n.n_evals}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(range(1, len(b.errors) + 1), b.errors, "o-", label="Bisection")
    ax.semilogy(range(1, len(n.errors) + 1), n.errors, "s-", label="Newton-Raphson")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)

elif choice == "ODE Solvers":
    steps = st.sidebar.slider("Steps N on [0, 4]", 10, 200, 40, 10)
    f = lambda t, y: -2.0 * y
    exact = lambda t: np.exp(-2.0 * t)
    t_e, y_e, r_e = forward_euler(f, 0.0, 4.0, [1.0], n_steps=steps, exact_fn=exact)
    t_h, y_h, r_h = heun_method(f, 0.0, 4.0, [1.0], n_steps=steps, exact_fn=exact)
    st.write(f"Forward Euler final error: `{r_e.errors[-1]:.3e}` | Heun RK2 final error: `{r_h.errors[-1]:.3e}`")
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(0.0, 4.0, 200)
    ax.plot(grid, exact(grid), "k-", label="Exact")
    ax.plot(t_e, y_e[:, 0], "o--", markersize=3, label="Forward Euler")
    ax.plot(t_h, y_h[:, 0], "s-", markersize=3, label="Heun RK2")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)

elif choice == "Jacobi Iteration":
    n = st.sidebar.slider("Grid Size n", 5, 40, 15, 5)
    h = 1.0 / (n + 1)
    A = (2.0 * np.eye(n) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / (h**2)
    x_exact = np.ones(n)
    b = A @ x_exact
    res = jacobi_solve(A, b, tol=1e-8, max_iter=10000, exact_x=x_exact)
    st.write(f"Converged: `{res.converged}` | Iterations: `{res.iterations}` | Residual: `{res.residual_norm:.3e}`")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(range(1, len(res.errors) + 1), res.errors, "o-", label=f"n={n}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)

elif choice == "Gradient Descent":
    lr = st.sidebar.slider("Learning Rate", 0.01, 0.25, 0.10, 0.01)
    grad_f = lambda x: np.array([x[0], 10.0 * x[1]])
    res = gradient_descent(grad_f, x0=np.array([5.0, 5.0]), lr=lr, tol=1e-8, max_iter=200, exact_x=np.zeros(2))
    st.write(f"Converged: `{res.converged}` | Iterations: `{res.iterations}` | Final error: `{res.errors[-1]:.3e}`")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(range(1, len(res.errors) + 1), res.errors, "o-", label=f"lr={lr:.2f}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    st.pyplot(fig)
else:
    info = machine_precision_info(np.float64)
    st.subheader("Machine precision")
    c1, c2 = st.columns(2)
    c1.metric("dtype", info["dtype"])
    c2.metric("Machine epsilon", f"{info['machine_epsilon']:.3e}")

    sweep = finite_difference_sweep(np.sin, np.cos, x=1.0)
    cancellation = catastrophic_cancellation_demo(a=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].loglog(sweep.grid, sweep.errors, "o-")
    axes[0].set_title("Forward-difference error")
    axes[0].set_xlabel("Step size h")
    axes[0].set_ylabel("Absolute error")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.5)
    axes[1].loglog(cancellation["x"], cancellation["naive_error"], "o-", label="Naive expression")
    axes[1].loglog(cancellation["x"], cancellation["stable_error"], "s-", label="Stable expression")
    axes[1].set_title("Catastrophic cancellation")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("Absolute error vs. reference")
    axes[1].grid(True, which="both", linestyle="--", alpha=0.5)
    axes[1].legend()
    fig.tight_layout()
    st.pyplot(fig)
