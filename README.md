# Numerical Methods Laboratory

An experimental scientific computing toolkit for implementing, benchmarking, and analysing classical numerical algorithms, with emphasis on numerical accuracy, convergence behaviour, floating-point precision, and computational efficiency.

## Installation & Quickstart

```bash
git clone https://github.com/TahaZirizer/numerical-methods-lab.git
cd numerical-methods-lab
```

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
pip install --no-build-isolation -e .
```

```bash
pytest -v
python -m experiments.run_all
```

Optional interactive app:

```bash
pip install streamlit
streamlit run app.py
```

## Visual Results & Comparisons

* **Root Finding (`results/figures/roots_comparison.png`):** Compares linear Bisection against quadratic Newton-Raphson across iterations, function evaluations, and error decay.
* **ODE Integration (`results/figures/ode_comparison.png`):** Compares Forward Euler ($O(h)$) and Heun's method ($O(h^2)$) across step sizes and evaluation counts.
* **Linear Systems (`results/figures/jacobi_comparison.png`):** Shows how refining the 1D Poisson grid increases Jacobi iteration counts as the spectral radius approaches $1$.
* **Optimization (`results/figures/gd_comparison.png`):** Shows step-size sensitivity--slow convergence for small step sizes, fast convergence for moderate step sizes, and divergence above the stability threshold.
* **Floating-Point Precision (`results/figures/fp_precision.png`):** Shows finite-difference truncation vs. rounding error and catastrophic cancellation in $\sqrt{1+x} - \sqrt{1}$ for small $x$.

## Limitations & Failure Modes

* **Bisection:** Requires an opposite-sign bracket and converges linearly, making high-precision targets slow.
* **Newton-Raphson:** Can fail or diverge when derivatives vanish or are near zero, when initial guesses are poor, or at multiple roots.
* **Forward Euler & Heun:** Explicit step sizes that are too large for the problem's dynamics cause large errors or numerical instability.
* **Jacobi Iteration:** Convergence is not guaranteed on arbitrary matrices; requires favourable spectral radius / diagonal dominance.
* **Gradient Descent:** Sensitive to learning rate and ill-conditioning; step sizes above the stability limit diverge.
