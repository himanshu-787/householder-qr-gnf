"""
Unit and Mathematical Tests for Householder QR Factorization & Numerical Stability.
"""

import pytest
import numpy as np
from scipy.linalg import solve_triangular

from hqr_gnf.householder import (
    blues_norm,
    householder_reflector,
    householder_qr,
    apply_q_transpose,
    apply_q,
    back_substitution,
    estimate_condition_number,
)


def test_blues_norm_dynamic_range():
    """Verify Blue's scaling prevents underflow and overflow."""
    # Underflow regime: components around 1e-120
    x_tiny = np.full(10, 1e-120)
    norm_tiny, scale_tiny = blues_norm(x_tiny)
    expected_tiny = np.sqrt(10) * 1e-120
    assert np.isclose(norm_tiny, expected_tiny, rtol=1e-12)

    # Overflow regime: components around 1e+120
    x_huge = np.full(10, 1e+120)
    norm_huge, scale_huge = blues_norm(x_huge)
    expected_huge = np.sqrt(10) * 1e+120
    assert np.isclose(norm_huge, expected_huge, rtol=1e-12)

    # Zero vector
    x_zero = np.zeros(5)
    norm_zero, _ = blues_norm(x_zero)
    assert norm_zero == 0.0


def test_householder_reflector_elementary():
    """Verify elementary Householder reflector zeroing property."""
    rng = np.random.RandomState(42)
    x = rng.randn(6)
    u, gamma, rho = householder_reflector(x)

    H = np.eye(6) - gamma * np.outer(u, u)
    Hx = H @ x

    # Hx should have first component == rho, rest == 0
    assert np.isclose(Hx[0], rho, atol=1e-12)
    assert np.allclose(Hx[1:], 0.0, atol=1e-12)

    # Involutory and orthogonal: H^T H == I and H == H^T
    assert np.allclose(H @ H.T, np.eye(6), atol=1e-12)
    assert np.allclose(H, H.T, atol=1e-12)


def test_householder_qr_reconstruction_and_orthogonality():
    """Verify QR factorization accuracy and orthogonality."""
    rng = np.random.RandomState(101)
    m, n = 25, 8
    A = rng.randn(m, n)

    R_hat, reflectors, gammas = householder_qr(A)

    # Verify R_hat is upper triangular
    assert np.allclose(np.tril(R_hat, -1), 0.0, atol=1e-14)

    # Verify matrix-free Q application matches Q * R_hat == A
    # Construct Q explicitly from reflectors for verification:
    Q_explicit = np.eye(m)
    for j in range(n):
        u = reflectors[j]
        gamma = gammas[j]
        H_j = np.eye(m)
        H_j[j:m, j:m] -= gamma * np.outer(u, u)
        Q_explicit = Q_explicit @ H_j

    Q1 = Q_explicit[:, :n]
    reconstructed_A = Q1 @ R_hat
    rel_error = np.linalg.norm(A - reconstructed_A, "fro") / np.linalg.norm(A, "fro")
    assert rel_error < 1e-13

    # Verify orthogonality Q1^T Q1 == I_n
    assert np.allclose(Q1.T @ Q1, np.eye(n), atol=1e-13)


def test_condition_number_invariance():
    """
    Verify fundamental theorem: kappa(R_hat) == kappa(A),
    whereas normal equations square it: kappa(A^T A) == kappa(A)^2.
    """
    rng = np.random.RandomState(202)
    m, n = 30, 10
    U, _ = np.linalg.qr(rng.randn(m, n))
    V, _ = np.linalg.qr(rng.randn(n, n))
    
    # Prescribe singular values with condition number 1e6
    s = np.geomspace(1.0, 1e-6, n)
    A = U @ np.diag(s) @ V.T

    R_hat, _, _ = householder_qr(A)
    kappa_A = float(s[0] / s[-1])
    kappa_R = estimate_condition_number(R_hat)
    
    ATA = A.T @ A
    s_ATA = np.linalg.svd(ATA, compute_uv=False)
    kappa_ATA = float(s_ATA[0] / s_ATA[-1])

    # Condition number of R matches A
    assert np.isclose(kappa_R, kappa_A, rtol=1e-2)

    # Normal equations squares the condition number
    assert np.isclose(kappa_ATA, kappa_A ** 2, rtol=1e-1)


def test_matrix_free_q_transpose():
    """Verify apply_q_transpose matches explicit matrix multiplication."""
    rng = np.random.RandomState(303)
    m, n = 20, 6
    A = rng.randn(m, n)
    b = rng.randn(m)

    R_hat, reflectors, gammas = householder_qr(A)
    c_matrix_free = apply_q_transpose(reflectors, gammas, b)

    # Compute Q explicitly
    Q = np.eye(m)
    for j in range(n):
        u = reflectors[j]
        gamma = gammas[j]
        H_j = np.eye(m)
        H_j[j:m, j:m] -= gamma * np.outer(u, u)
        Q = Q @ H_j

    c_explicit = Q.T @ b
    assert np.allclose(c_matrix_free, c_explicit, atol=1e-13)


def test_back_substitution():
    """Verify back_substitution against scipy.linalg.solve_triangular."""
    rng = np.random.RandomState(404)
    n = 12
    R = np.triu(rng.randn(n, n))
    # Ensure well-conditioned diagonal
    np.fill_diagonal(R, np.diag(R) + 2.0)
    c = rng.randn(n)

    p_our = back_substitution(R, c)
    p_scipy = solve_triangular(R, c)

    assert np.allclose(p_our, p_scipy, atol=1e-13)
