"""
1D Non-Linear Elliptic Boundary Value Problem Parameter Inversion.

Solves the inverse coefficient problem:
    - d/ds ( a(s) du/ds ) + u^3 = g(s),   s in (0, 1)
    u(0) = u(1) = 0
Given discrete noisy measurements of state u(s) at sensor points, estimate
the diffusion coefficient function a(s) > 0.
"""

from typing import Tuple, Optional
import numpy as np
from scipy.optimize import root


class NonlinearEllipticBVP:
    """
    Finite-difference forward and inverse solver for:
        - d/ds [ a(s) du/ds ] + u(s)^3 = g(s)
        u(0) = u(1) = 0
    where a(s) = sum_{k=1}^n x_k * phi_k(s) is represented using smooth basis functions.
    """

    def __init__(
        self,
        num_grid: int = 50,
        num_params: int = 10,
        source_amp: float = 10.0,
        noise_level: float = 1e-4,
        seed: int = 42,
    ):
        self.num_grid = num_grid
        self.num_params = num_params
        self.source_amp = source_amp
        self.noise_level = noise_level
        self.seed = seed

        # Spatial grid s in [0, 1]
        self.s = np.linspace(0.0, 1.0, num_grid)
        self.ds = 1.0 / (num_grid - 1)
        self.interior_s = self.s[1:-1]
        self.n_int = len(self.interior_s)

        # Source term g(s) = source_amp * sin(pi * s)
        self.g = self.source_amp * np.sin(np.pi * self.interior_s)

        # True coefficient parameters
        rng = np.random.RandomState(seed)
        self.x_true = 1.5 + 0.8 * np.sin(2.0 * np.pi * np.linspace(0, 1, num_params))
        
        # Basis centers for Gaussian RBFs parameterizing a(s)
        self.centers = np.linspace(0.1, 0.9, num_params)
        self.width = 0.15

        # Solve for clean true state u_true
        self.u_true = self.forward_solve(self.x_true)
        self.noise = rng.normal(0.0, noise_level, size=len(self.u_true))
        self.u_noisy = self.u_true + self.noise

    def _eval_a(self, x: np.ndarray, s_pts: np.ndarray) -> np.ndarray:
        """Evaluate diffusion coefficient a(s) = sum x_k * phi_k(s) + 0.5."""
        diff = s_pts[:, None] - self.centers[None, :]
        phi = np.exp(-(diff ** 2) / (2.0 * self.width ** 2))
        return 0.5 + np.maximum(phi @ x, 0.05)

    def forward_solve(self, x: np.ndarray) -> np.ndarray:
        """
        Solve non-linear BVP:
            - (a_{i+1/2}(u_{i+1} - u_i) - a_{i-1/2}(u_i - u_{i-1})) / ds^2 + u_i^3 = g_i
        via Newton-Krylov solver.
        """
        # Half-grid evaluations of a(s)
        s_half = 0.5 * (self.s[:-1] + self.s[1:])
        a_half = self._eval_a(x, s_half)
        ds2 = self.ds ** 2

        def residual(u_int: np.ndarray) -> np.ndarray:
            # Full state with boundary conditions u[0] = u[-1] = 0
            u = np.zeros(self.num_grid)
            u[1:-1] = u_int

            flux_right = a_half[1:] * (u[2:] - u[1:-1]) / ds2
            flux_left = a_half[:-1] * (u[1:-1] - u[:-2]) / ds2
            diffusion = -(flux_right - flux_left)
            reaction = u_int ** 3
            return diffusion + reaction - self.g

        # Initial guess for state
        u0 = np.zeros(self.n_int)
        sol = root(residual, u0, method="hybr")
        return sol.x

    def F(self, x: np.ndarray) -> np.ndarray:
        """Forward mapping from parameter x to simulated state u."""
        return self.forward_solve(x)

    def residual(self, x: np.ndarray) -> np.ndarray:
        """Residual r(x) = u(x) - u_noisy."""
        return self.F(x) - self.u_noisy

    def get_initial_guess(self) -> np.ndarray:
        """Initial guess x0: constant diffusion field."""
        return np.ones(self.num_params, dtype=np.float64) * 1.0
