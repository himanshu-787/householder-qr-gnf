"""
HQR-GNF: Backward-Stable Householder-QR Preconditioned Gauss-Newton Flow.
"""

from hqr_gnf.householder import (
    householder_qr,
    apply_q_transpose,
    apply_q,
    back_substitution,
    blues_norm,
    estimate_condition_number,
)
from hqr_gnf.line_search import armijo_backtracking
from hqr_gnf.optimizer import HouseholderGaussNewton, OptimizationResult
from hqr_gnf.dynamical_system import ContinuousQRNeuralFlow
from hqr_gnf.baselines import (
    LevenbergMarquardtNormalEquations,
    SteepestDescentArmijo,
    PolyakHeavyBall,
    AdamOptimizer,
    SciPyLMWrapper,
)

__all__ = [
    "householder_qr",
    "apply_q_transpose",
    "apply_q",
    "back_substitution",
    "blues_norm",
    "estimate_condition_number",
    "armijo_backtracking",
    "HouseholderGaussNewton",
    "OptimizationResult",
    "ContinuousQRNeuralFlow",
    "LevenbergMarquardtNormalEquations",
    "SteepestDescentArmijo",
    "PolyakHeavyBall",
    "AdamOptimizer",
    "SciPyLMWrapper",
]
