import numpy as np
from numlab import (
    bisection,
    forward_euler,
    gradient_descent,
    heun_method,
    jacobi_solve,
    newton_raphson,
)


def test_root_finding_accuracy():
    f = lambda x: x**2 - 4.0
    df = lambda x: 2.0 * x
    b_res = bisection(f, 0.0, 5.0, tol=1e-9, exact_root=2.0)
    n_res = newton_raphson(f, df, x0=3.0, tol=1e-9, exact_root=2.0)
    assert b_res.converged and abs(b_res.solution - 2.0) < 1e-8
    assert n_res.converged and abs(n_res.solution - 2.0) < 1e-9


def test_ode_higher_order_accuracy():
    f = lambda t, y: -y
    exact = lambda t: np.exp(-t)
    _, _, eu = forward_euler(f, 0.0, 1.0, [1.0], n_steps=50, exact_fn=exact)
    _, _, he = heun_method(f, 0.0, 1.0, [1.0], n_steps=50, exact_fn=exact)
    assert he.errors[-1] < eu.errors[-1]


def test_jacobi_solves_diagonally_dominant():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([7.0, 7.0])
    res = jacobi_solve(A, b, tol=1e-10, exact_x=np.array([7.0 / 3.0, 7.0 / 3.0]))
    assert res.converged
    assert np.allclose(res.solution, [7.0 / 3.0, 7.0 / 3.0], atol=1e-8)


def test_gradient_descent_minimizes_quadratic():
    grad_f = lambda x: 2.0 * (x - np.array([3.0, -2.0]))
    res = gradient_descent(grad_f, x0=np.array([0.0, 0.0]), lr=0.2, tol=1e-9, max_iter=200)
    assert res.converged
    assert np.allclose(res.solution, [3.0, -2.0], atol=1e-7)