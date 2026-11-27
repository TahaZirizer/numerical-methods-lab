import numpy as np
import pytest

from numlab.benchmark import format_benchmark_table
from numlab.floating_point import (
    catastrophic_cancellation_demo,
    finite_difference_sweep,
    machine_precision_info,
)
from numlab.linear_systems import jacobi_solve
from numlab.ode_solvers import forward_euler, heun_method
from numlab.optimization import gradient_descent
from numlab.root_finding import bisection, newton_raphson


# Root finding -----------------------------------------------------------------

def test_bisection_accuracy_and_iteration_limit():
    f = lambda x: x**2 - 4.0
    loose = bisection(f, 0.0, 5.0, tol=1e-2, exact_root=2.0)
    tight = bisection(f, 0.0, 5.0, tol=1e-10, exact_root=2.0)
    limited = bisection(f, 0.0, 5.0, tol=1e-15, max_iter=2)
    assert tight.iterations > loose.iterations
    assert tight.converged and abs(tight.solution - 2.0) < 1e-9
    assert not limited.converged
    assert limited.termination_reason == "maximum_iterations_reached"


@pytest.mark.parametrize("a,b,expected", [(0.0, 2.0, 0.0), (1.0, 2.0, 1.0)])
def test_bisection_returns_endpoint_roots(a, b, expected):
    result = bisection(lambda x: (x - expected) * (x - 3.0), a, b)
    assert result.converged
    assert result.iterations == 0
    assert result.solution == expected


def test_bisection_rejects_bad_intervals_and_values():
    with pytest.raises(ValueError):
        bisection(lambda x: x**2 + 1.0, -1.0, 1.0)
    with pytest.raises(ValueError):
        bisection(lambda x: x, 2.0, 1.0)
    with pytest.raises(ValueError):
        bisection(lambda x: np.nan, -1.0, 1.0)
    with pytest.raises(ValueError):
        bisection(lambda x: x, 0.0, 1.0, tol=0.0)


def test_newton_raphson_converges_and_handles_initial_root():
    f = lambda x: x**2 - 4.0
    df = lambda x: 2.0 * x
    result = newton_raphson(f, df, x0=3.0, tol=1e-11, exact_root=2.0)
    assert result.converged
    assert abs(result.solution - 2.0) < 1e-10
    initial = newton_raphson(f, df, x0=2.0)
    assert initial.converged and initial.iterations == 0


def test_newton_raphson_zero_derivative_and_nonfinite_step():
    with pytest.raises(ZeroDivisionError):
        newton_raphson(lambda x: x**2 - 1.0, lambda x: 2.0 * x, x0=0.0)
    result = newton_raphson(lambda x: 1e308, lambda x: 1e-308, x0=1.0, max_iter=2)
    assert not result.converged
    assert result.termination_reason in {"non_finite_step", "non_finite_iterate"}


def test_root_finders_validate_iteration_count():
    with pytest.raises(ValueError):
        bisection(lambda x: x, -1, 1, max_iter=0)
    with pytest.raises(ValueError):
        newton_raphson(lambda x: x, lambda x: 1, 1, max_iter=1.5)


# ODE solvers ------------------------------------------------------------------

def test_ode_step_sizes_and_heun_accuracy():
    f = lambda t, y: -y
    exact = lambda t: np.array([np.exp(-t)])
    _, _, e_coarse = forward_euler(f, 0.0, 1.0, [1.0], 10, exact)
    _, _, e_fine = forward_euler(f, 0.0, 1.0, [1.0], 100, exact)
    _, _, h_fine = heun_method(f, 0.0, 1.0, [1.0], 100, exact)
    assert e_fine.errors[-1] < e_coarse.errors[-1]
    assert h_fine.errors[-1] < e_fine.errors[-1]
    assert e_fine.n_evals == 100
    assert h_fine.n_evals == 200
    assert not e_fine.converged  # fixed-step integration is not a convergence test
    assert "convergence_not_assessed" in e_fine.termination_reason


@pytest.mark.parametrize("solver", [forward_euler, heun_method])
def test_ode_validates_steps_times_and_state(solver):
    f = lambda t, y: -y
    with pytest.raises(ValueError):
        solver(f, 0.0, 1.0, [1.0], 0)
    with pytest.raises(ValueError):
        solver(f, 1.0, 1.0, [1.0], 10)
    with pytest.raises(ValueError):
        solver(f, 0.0, 1.0, [[1.0]], 10)
    with pytest.raises(ValueError):
        solver(f, 0.0, 1.0, [1.0], 10, exact_fn=lambda t: [1.0, 2.0])


@pytest.mark.parametrize("solver", [forward_euler, heun_method])
def test_ode_rejects_bad_derivative_shape_and_nonfinite_values(solver):
    with pytest.raises(ValueError):
        solver(lambda t, y: np.array([1.0, 2.0]), 0, 1, [1.0], 2)
    with pytest.raises(FloatingPointError):
        solver(lambda t, y: np.array([np.inf]), 0, 1, [1.0], 2)


def test_ode_supports_backward_integration_and_scalar_rhs():
    f = lambda t, y: 1.0  # scalar derivative is accepted for a one-value state
    t, y, _ = forward_euler(f, 1.0, 0.0, [1.0], 10)
    assert t[-1] == 0.0
    assert np.isclose(y[-1, 0], 0.0)


# Linear systems ---------------------------------------------------------------

def test_jacobi_solution_and_residual():
    A = np.array([[4.0, -1.0], [-1.0, 4.0]])
    b = np.array([7.0, 7.0])
    result = jacobi_solve(A, b, tol=1e-10, exact_x=np.array([7 / 3, 7 / 3]))
    assert result.converged
    assert np.allclose(result.solution, [7 / 3, 7 / 3], atol=1e-9)
    assert result.residual_norm <= 1e-10


def test_jacobi_initial_guess_can_already_satisfy_system():
    A = np.eye(2)
    b = np.array([1.0, 2.0])
    result = jacobi_solve(A, b, x0=b, tol=1e-12)
    assert result.converged and result.iterations == 0


@pytest.mark.parametrize("A,b", [
    (np.ones((2, 3)), np.ones(2)),
    (np.eye(2), np.ones(3)),
    (np.array([[0.0, 1.0], [1.0, 2.0]]), np.ones(2)),
    (np.array([[np.nan]]), np.ones(1)),
])
def test_jacobi_rejects_invalid_systems(A, b):
    with pytest.raises(ValueError):
        jacobi_solve(A, b)


def test_jacobi_validates_initial_guess_and_controls():
    with pytest.raises(ValueError):
        jacobi_solve(np.eye(2), np.ones(2), x0=np.ones(3))
    with pytest.raises(ValueError):
        jacobi_solve(np.eye(2), np.ones(2), tol=-1)
    with pytest.raises(ValueError):
        jacobi_solve(np.eye(2), np.ones(2), max_iter=0)


# Optimization -----------------------------------------------------------------

def test_gradient_descent_convergence_and_divergence():
    grad_f = lambda x: np.array([2.0 * x[0], 20.0 * x[1]])
    good = gradient_descent(grad_f, x0=np.array([5.0, 5.0]), lr=0.05, tol=1e-8, max_iter=500)
    bad = gradient_descent(grad_f, x0=np.array([5.0, 5.0]), lr=0.15, tol=1e-8, max_iter=50)
    assert good.converged
    assert not bad.converged and bad.errors[-1] > bad.errors[0]
    assert "| Method |" in format_benchmark_table([good, bad])
    assert "Peak Mem" not in format_benchmark_table([good, bad])


def test_gradient_descent_objective_is_recorded_separately():
    objective = lambda x: float(0.5 * np.dot(x, x))
    gradient = lambda x: x
    result = gradient_descent(gradient, [2.0, -1.0], lr=0.1, f=objective, exact_x=[0.0, 0.0])
    assert result.objective_values
    assert len(result.objective_values) == len(result.errors)
    assert result.n_evals == 2 * len(result.errors)


def test_gradient_descent_rejects_invalid_inputs_and_gradient():
    with pytest.raises(ValueError):
        gradient_descent(lambda x: x, [1.0], lr=0)
    with pytest.raises(ValueError):
        gradient_descent(lambda x: x, [[1.0]])
    with pytest.raises(ValueError):
        gradient_descent(lambda x: np.ones(2), [1.0])
    with pytest.raises(ValueError):
        gradient_descent(lambda x: x, [1.0], exact_x=[1.0, 2.0])


def test_gradient_descent_stops_on_nonfinite_gradient():
    result = gradient_descent(lambda x: np.full_like(x, np.nan), [1.0])
    assert not result.converged
    assert result.termination_reason == "non_finite_gradient"


# Floating-point experiments ---------------------------------------------------

def test_floating_point_precision_and_cancellation():
    info = machine_precision_info(np.float64)
    assert info["one_plus_eps_minus_one"] == info["machine_epsilon"]
    assert info["one_plus_half_eps_minus_one"] == 0.0
    result = catastrophic_cancellation_demo(a=1.0)
    assert np.all(result["stable_error"] < 1e-15)


def test_floating_point_helpers_validate_inputs():
    with pytest.raises(TypeError):
        machine_precision_info(np.int64)
    with pytest.raises(ValueError):
        catastrophic_cancellation_demo(a=0.0)
    with pytest.raises(ValueError):
        finite_difference_sweep(np.sin, np.cos, x=np.nan)
    with pytest.raises(ValueError):
        finite_difference_sweep(np.sin, np.cos, x=1.0, exponents=range(0))


def test_finite_difference_sweep_has_expected_shape():
    result = finite_difference_sweep(np.sin, np.cos, 1.0, exponents=range(-1, -5, -1))
    assert result.grid.shape == (4,)
    assert len(result.errors) == 4
    assert all(error >= 0 for error in result.errors)
