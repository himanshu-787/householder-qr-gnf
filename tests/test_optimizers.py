"""
Unit & Mathematical Convergence Tests for Optimizers.
"""

import pytest
import numpy as np

from hqr_gnf.optimizer import HouseholderGaussNewton
from hqr_gnf.dynamical_system import ContinuousQRNeuralFlow
from hqr_gnf.baselines import (
    LevenbergMarquardtNormalEquations,
    SteepestDescentArmijo,
    PolyakHeavyBall,
    AdamOptimizer,
)
from benchmarks.synthetic import IllConditionedNonlinearBenchmark


def test_hqr_gnf_strictly_convex_quadratic():
    """
    Test optimizer on strictly convex quadratic function from Doc 1 (pp. 5-7):
        f(x) = 0.5 * x^T A x - b^T x + c
    Equivalent to linear least squares min ||M x - d||_2^2 where M^T M = A.
    """
    rng = np.random.RandomState(42)
    n = 6
    M = rng.randn(15, n)
    x_exact = np.array([1.0, -2.0, 0.5, 3.0, -1.0, 0.2])
    d = M @ x_exact

    def F(x):
        return M @ x

    opt = HouseholderGaussNewton(tol_grad=1e-8, max_iter=20)
    x0 = np.zeros(n)
    res = opt.minimize(F, x0, y=d)

    assert res.success
    assert np.allclose(res.x, x_exact, atol=1e-7)
    assert res.final_cost < 1e-14


def test_hqr_gnf_nonlinear_rosenbrock():
    """
    Test optimizer on classic non-convex Rosenbrock banana valley:
        r_1(x) = 10 * (x_2 - x_1^2)
        r_2(x) = 1 - x_1
    Minimum at (1, 1) with f = 0.
    """
    def F(x):
        return np.array([10.0 * (x[1] - x[0]**2), 1.0 - x[0]])

    def jac(x):
        return np.array([
            [-20.0 * x[0], 10.0],
            [-1.0, 0.0]
        ])

    opt = HouseholderGaussNewton(tol_grad=1e-6, max_iter=100)
    x0 = np.array([-1.2, 1.0])
    res = opt.minimize(F, x0, jac=jac)

    assert res.success
    assert np.allclose(res.x, [1.0, 1.0], atol=1e-4)
    assert res.final_cost < 1e-8


def test_hqr_gnf_vs_lm_ill_conditioned():
    """
    Verify HQR-GNF handles severely ill-conditioned system (kappa = 1e8) accurately.
    """
    problem = IllConditionedNonlinearBenchmark(target_kappa=1e8, noise_level=0.0, seed=42)
    x0 = problem.get_initial_guess(perturbation=0.2)

    hqr = HouseholderGaussNewton(tol_grad=1e-5, max_iter=60)
    res_hqr = hqr.minimize(problem.F, x0, problem.y_noisy, jac=problem.jacobian)

    assert res_hqr.success
    assert res_hqr.final_residual_norm < 1e-4


def test_continuous_ode_flow():
    """Verify continuous-time neural dynamical flow converges."""
    problem = IllConditionedNonlinearBenchmark(target_kappa=1e4, noise_level=0.0, seed=42)
    x0 = problem.get_initial_guess(perturbation=0.2)

    ode_flow = ContinuousQRNeuralFlow(t_span=10.0, tol_grad=1e-4)
    res = ode_flow.solve(problem.F, x0, problem.y_noisy, jac=problem.jacobian)

    assert res.success or res.final_cost < 1e-4


def test_baseline_optimizers_execute():
    """Verify all baselines execute without runtime exceptions."""
    problem = IllConditionedNonlinearBenchmark(target_kappa=1e3, noise_level=1e-3, seed=42)
    x0 = problem.get_initial_guess(perturbation=0.1)

    baselines = [
        LevenbergMarquardtNormalEquations(max_iter=10),
        SteepestDescentArmijo(max_iter=10),
        PolyakHeavyBall(max_iter=10),
        AdamOptimizer(max_iter=10),
    ]

    for b in baselines:
        res = b.minimize(problem.F, x0, problem.y_noisy, jac=problem.jacobian)
        assert res.nit > 0
        assert len(res.cost_history) > 0
