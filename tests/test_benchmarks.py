"""
Tests for Benchmark Problems & Jacobian Consistency.
"""

import pytest
import numpy as np

from benchmarks.synthetic import IllConditionedNonlinearBenchmark
from benchmarks.bvp_1d import NonlinearEllipticBVP
from benchmarks.eit_2d import ElectricalImpedanceTomography2D
from hqr_gnf.optimizer import numerical_jacobian


def test_synthetic_jacobian_accuracy():
    """Verify analytical Jacobian matches numerical finite differences."""
    bench = IllConditionedNonlinearBenchmark(target_kappa=1e4, seed=42)
    x = bench.get_initial_guess()

    J_analytic = bench.jacobian(x)
    J_numeric = numerical_jacobian(bench.F, x, eps=1e-7)

    rel_error = np.linalg.norm(J_analytic - J_numeric) / np.linalg.norm(J_analytic)
    assert rel_error < 1e-4


def test_bvp_forward_solution():
    """Verify BVP forward solver produces smooth, zero-boundary state."""
    bvp = NonlinearEllipticBVP(num_grid=30, num_params=8, seed=42)
    x0 = bvp.get_initial_guess()
    u = bvp.forward_solve(x0)

    assert len(u) == bvp.n_int
    assert np.all(np.isfinite(u))
    # State values should be positive under positive sinusoidal source
    assert np.all(u >= -1e-6)


def test_eit_jacobian_accuracy():
    """Verify EIT Jacobian matches numerical finite differences."""
    eit = ElectricalImpedanceTomography2D(num_electrodes=16, num_params=10, seed=42)
    x = eit.get_initial_guess()

    J_analytic = eit.jacobian(x)
    J_numeric = numerical_jacobian(eit.forward, x, eps=1e-7)

    rel_error = np.linalg.norm(J_analytic - J_numeric) / np.linalg.norm(J_analytic)
    assert rel_error < 1e-4
