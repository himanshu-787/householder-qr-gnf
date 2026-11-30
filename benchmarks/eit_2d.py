"""
2D Electrical Impedance Tomography (EIT) Inverse Problem Benchmark.

Reconstructs internal conductivity distribution sigma(x, y) on a 2D circular
domain from boundary voltage measurements induced by trigonometric current patterns:
    div ( sigma(x, y) grad u ) = 0 in Omega
    sigma du/dn = j on dOmega
"""

from typing import Tuple, List
import numpy as np


class ElectricalImpedanceTomography2D:
    """
    Simplified 2D circular mesh EIT forward and inverse solver.
    """

    def __init__(
        self,
        num_electrodes: int = 16,
        num_params: int = 12,
        noise_level: float = 1e-4,
        seed: int = 42,
    ):
        self.num_electrodes = num_electrodes
        self.num_params = num_params
        self.noise_level = noise_level
        self.seed = seed

        # Electrode angular positions on unit circle
        self.theta = np.linspace(0, 2 * np.pi, num_electrodes, endpoint=False)
        self.elec_x = np.cos(self.theta)
        self.elec_y = np.sin(self.theta)

        # RBF basis centers for parameterizing conductivity perturbation
        rng = np.random.RandomState(seed)
        r_centers = rng.uniform(0.2, 0.7, size=num_params)
        th_centers = rng.uniform(0.0, 2 * np.pi, size=num_params)
        self.cx = r_centers * np.cos(th_centers)
        self.cy = r_centers * np.sin(th_centers)
        self.rbf_sigma = 0.25

        # True anomaly: high conductivity target at (0.4, 0.3)
        self.x_true = np.zeros(num_params)
        self.x_true[0] = 2.0
        self.x_true[1] = -1.5

        # Measurement simulation matrix (forward mapping approximation)
        # Boundary voltage response is non-linear in conductivity perturbations
        self.K = np.zeros((num_electrodes, num_params))
        for i in range(num_electrodes):
            for j in range(num_params):
                dist_sq = (self.elec_x[i] - self.cx[j]) ** 2 + (self.elec_y[i] - self.cy[j]) ** 2
                self.K[i, j] = 1.0 / (dist_sq + 0.1)

        # Baseline voltages
        self.v_base = np.sin(self.theta) * 2.0
        self.v_true = self.forward(self.x_true)
        self.noise = rng.normal(0.0, noise_level, size=num_electrodes)
        self.v_noisy = self.v_true + self.noise

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward non-linear model:
            V(x) = v_base + K @ x - 0.2 * tanh(K @ x)
        """
        Kx = self.K @ x
        return self.v_base + Kx - 0.2 * np.tanh(Kx)

    def F(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def residual(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x) - self.v_noisy

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        Kx = self.K @ x
        sech_sq = 1.0 - np.tanh(Kx) ** 2
        d_tanh = sech_sq[:, None] * self.K
        return self.K - 0.2 * d_tanh

    def get_initial_guess(self) -> np.ndarray:
        return np.zeros(self.num_params, dtype=np.float64)
