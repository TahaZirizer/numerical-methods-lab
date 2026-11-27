# Numerical Methods Laboratory

A modular Python laboratory implementing core numerical algorithms for root finding, ordinary differential equations (ODEs), linear systems, and continuous optimization, paired with empirical error, convergence-rate, and computational-cost benchmarks.

## Implemented Methods

1. **Root Finding (`src/numlab/root_finding.py`)**
   * **Bisection Method:** Bracketing solver with guaranteed linear convergence on continuous sign-change intervals.
   * **Newton-Raphson Method:** Derivative-based tangent solver achieving local quadratic convergence.
2. **Initial Value Problems / ODEs (`src/numlab/ode_solvers.py`)**
   * **Forward Euler:** Explicit first-order integrator (O(h) global error, 1 function evaluation per step).
   * **Heun's Method (RK2):** Predictor-corrector second-order Runge-Kutta integrator (O(h^2) global error, 2 function evaluations per step) included for accuracy-vs-cost comparison.
3. **Linear Systems (`src/numlab/linear_systems.py`)**
   * **Jacobi Iteration:** Stationary iterative solver for diagonally dominant / SPD linear systems Ax = b.
4. **Unconstrained Optimization (`src/numlab/optimization.py`)**
   * **Gradient Descent:** First-order steepest-descent optimizer with configurable step size (learning rate).

## Complexity & Convergence Summary

| Method | Problem Type | Convergence Rate | Cost per Iteration | Primary Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **Bisection** | Scalar root f(x)=0 | Linear (factor 0.5) | 1 f(x) eval | Slow to reach high precision |
| **Newton-Raphson** | Scalar root f(x)=0 | Quadratic | 1 f(x) + 1 f'(x) eval | Requires f'(x) and good x0 |
| **Forward Euler** | ODE y' = f(t, y) | First-order O(h) | 1 f(t,y) eval | Low accuracy; drift/instability at large h |
| **Heun (RK2)** | ODE y' = f(t, y) | Second-order O(h^2) | 2 f(t,y) evals | Twice the evaluations per step of Euler |
| **Jacobi Iteration** | Linear system Ax = b | Linear | 1 matrix-vector product | Slows as grid size n grows |
| **Gradient Descent** | Minimize f(x) | Linear | 1 grad f(x) eval | Oscillates/diverges if step size is too large |

## Installation & Quickstart

``powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-build-isolation -e .
pytest
python -m experiments.run_all
``n
## Experimental Comparisons & Analysis

### 1. Root Finding: Bisection vs. Newton-Raphson (x^3 - 2x - 5 = 0)
![Roots Comparison](results/figures/roots_comparison.png)

* **Observation:** On [2, 3] with tolerance 1e-12, Bisection requires 40 iterations (42 function evaluations), whereas Newton-Raphson reaches tight accuracy in 5 iterations (10 evaluations).
* **Why Newton-Raphson performs better:** Using local derivative information doubles accurate digits per step near the root once close enough, whereas Bisection only halves the bracket width each step.

### 2. ODE Integration: Forward Euler vs. Heun's Method (y' = -2y)
![ODE Comparison](results/figures/ode_comparison.png)

* **Observation:** With N = 40 steps (h = 0.1) over t in [0, 4], Heun's method achieves much lower final error than Forward Euler while using twice as many function evaluations per step, with log-log error scaling matching O(h) vs. O(h^2).
* **Why Heun performs better:** Forward Euler holds the initial slope across the entire step, while Heun averages predictor and corrector slopes across the step to cancel the leading error term.

### 3. Linear Systems: Jacobi Iteration on 1D Poisson Discretization
![Jacobi Comparison](results/figures/jacobi_comparison.png)

* **Observation:** Refining the 1D grid from n = 10 to n = 20 and n = 40 increases the iterations needed to reach the error tolerance.
* **Why convergence slows:** As grid resolution increases, the Jacobi iteration matrix's spectral radius moves closer to 1, slowing error reduction per iteration.

### 4. Optimization: Gradient Descent Step-Size Sensitivity
![Gradient Descent Comparison](results/figures/gd_comparison.png)

* **Observation:** On the quadratic objective f(x1, x2) = 0.5 * (x1^2 + 10 * x2^2), a small learning rate (0.02) converges slowly, a moderate learning rate (0.12) converges quickly, and an overly large learning rate (0.22) overshoots and diverges.
