"""
Synthetic Non-Linear Least Squares Problems with Controllable Condition Numbers.

Allows testing algorithms across the conditioning spectrum:
    kappa(J) in [10^2, 10^15]
to evaluate the exact point where normal-equations algorithms fail due to
condition number squaring.
"""

from typing import Tuple
import numpy as np


class IllConditionedNonlinearBenchmark:
    """
    Non-linear mapping F: R^n -> R^m (m >= n) with precisely controllable
    Jacobian condition number kappa in [10^2, 10^15].
    
    Formulation:
        F(x) = A @ x + nonlin_scale * tanh(A @ x) + 0.1 * [x_1^2, x_2^2, ..., x_n^2, 0, ..., 0]^T
    where A has prescribed singular values:
        sigma_i = sigma_max * (1.0 / target_kappa) ** ((i - 1) / (n - 1))
    so that kappa(A) = target_kappa.
    """

    def __init__(
        self,
        m: int = 40,
        n: int = 15,
        target_kappa: float = 1e8,
        nonlin_scale: float = 0.5,
        noise_level: float = 1e-4,
        seed: int = 42,
    ):
        self.m = m
        self.n = n
        self.target_kappa = target_kappa
        self.nonlin_scale = nonlin_scale
        self.noise_level = noise_level
        self.seed = seed

        # Generate deterministic ill-conditioned matrix A
        rng = np.random.RandomState(seed)
        U, _ = np.linalg.qr(rng.randn(m, n))
        V, _ = np.linalg.qr(rng.randn(n, n))

        # Geometric singular value decay from 1.0 down to 1.0 / target_kappa
        exponents = np.linspace(0.0, 1.0, n)
        singular_values = 1.0 * (1.0 / target_kappa) ** exponents
        self.A = U @ np.diag(singular_values) @ V.T

        # True solution and clean observations
        self.x_true = rng.uniform(-1.0, 1.0, size=n)
        self.y_clean = self._forward_clean(self.x_true)
        
        # Add Gaussian noise
        self.noise = rng.normal(0.0, noise_level, size=m) if noise_level > 0 else np.zeros(m)
        self.y_noisy = self.y_clean + self.noise

    def _forward_clean(self, x: np.ndarray) -> np.ndarray:
        Ax = self.A @ x
        res = Ax + self.nonlin_scale * np.tanh(Ax)
        
        # Quadratic non-linear term in first n components
        quad_term = np.zeros(self.m, dtype=np.float64)
        quad_term[:self.n] = 0.1 * (x ** 2)
        return res + quad_term

    def F(self, x: np.ndarray) -> np.ndarray:
        """Forward evaluation F(x)."""
        return self._forward_clean(x)

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Residual r(x) = F(x) - y."""
        return self.F(x) - self.y_noisy

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian J(x) in R^{m x n}."""
        Ax = self.A @ x
        # d/dx [tanh(Ax)] = diag(1 - tanh(Ax)^2) @ A
        sech_sq = 1.0 - np.tanh(Ax) ** 2
        d_tanh = (sech_sq[:, None]) * self.A
        
        # d/dx [quad_term] = 0.2 * diag(x) embedded in m x n
        d_quad = np.zeros((self.m, self.n), dtype=np.float64)
        for i in range(self.n):
            d_quad[i, i] = 0.2 * x[i]
            
        J = self.A + self.nonlin_scale * d_tanh + d_quad
        return J

    def get_initial_guess(self, perturbation: float = 0.5) -> np.ndarray:
        """Generate starting guess x0 near true solution."""
        rng = np.random.RandomState(self.seed + 101)
        return self.x_true + rng.normal(0.0, perturbation, size=self.n)
