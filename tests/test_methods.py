import numpy as np
import pytest
from numlab.benchmark import format_benchmark_table
from numlab.floating_point import catastrophic_cancellation_demo, machine_precision_info
from numlab.linear_systems import jacobi_solve
from numlab.ode_solvers import forward_euler, heun_method
from numlab.optimization import gradient_descent
from numlab.root_finding import bisection, newton_raphson


def test_roots_accuracy_and_tolerances():
    f = lambda x: x**2 - 4.0
    df = lambda x: 2.0 * x
    loose = bisection(f, 0.0, 5.0, tol=1e-2, exact_root=2.0)
    tight = bisection(f, 0.0, 5.0, tol=1e-10, exact_root=2.0)
    nr = newton_raphson(f, df, x0=3.0, tol=1e-11, exact_root=2.0)

    assert tight.iterations > loose.iterations
    assert abs(tight.solution - 2.0) < 1e-9
    assert nr.converged and abs(nr.solution - 2.0) < 1e-10


def test_roots_invalid_bracket_and_zero_derivative():
    with pytest.raises(ValueError):
        bisection(lambda x: x**2 + 1.0, -1.0, 1.0)
    with pytest.raises(ZeroDivisionError):
        newton_raphson(lambda x: x**2 - 1.0, lambda x: 2.0 * x, x0=0.0)


def test_ode_step_sizes_and_rk2_accuracy():
    f = lambda t, y: -y
    exact = lambda t: np.exp(-t)
    _, _, eu_coarse = forward_euler(f, 0.0, 1.0, [1.0], n_steps=10, exact_fn=exact)
    _, _, eu_fine = forward_euler(f, 0.0, 1.0, [1.0], n_steps=100, exact_fn=exact)
    _, _, he_fine = heun_method(f, 0.0, 1.0, [1.0], n_steps=100, exact_fn=exact)

    assert eu_fine.errors[-1] < eu_coarse.errors[-1]
    assert he_fine.errors[-1] < eu_fine.errors[-1]


def test_jacobi_solution_and_zero_diagonal():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([7.0, 7.0])
    sol = jacobi_solve(A, b, tol=1e-10, exact_x=np.array([7.0 / 3.0, 7.0 / 3.0]))
    assert sol.converged and np.allclose(sol.solution, [7.0 / 3.0, 7.0 / 3.0], atol=1e-8)

    with pytest.raises(ValueError):
        jacobi_solve(np.array([[0.0, 1.0], [1.0, 2.0]]), np.array([1.0, 2.0]))


def test_gradient_descent_convergence_and_divergence():
    grad_f = lambda x: np.array([2.0 * x[0], 20.0 * x[1]])
    ok = gradient_descent(grad_f, x0=np.array([5.0, 5.0]), lr=0.05, tol=1e-8, max_iter=500)
    div = gradient_descent(grad_f, x0=np.array([5.0, 5.0]), lr=0.15, tol=1e-8, max_iter=50)

    assert ok.converged
    assert not div.converged and div.errors[-1] > div.errors[0]
    assert "| Method |" in format_benchmark_table([ok, div])


def test_floating_point_precision():
    info = machine_precision_info(np.float64)
    assert info["one_plus_eps_minus_one"] == info["machine_epsilon"]
    assert info["one_plus_half_eps_minus_one"] == 0.0
    canc = catastrophic_cancellation_demo(a=1.0)
    assert np.all(canc["stable_error"] < 1e-15)
