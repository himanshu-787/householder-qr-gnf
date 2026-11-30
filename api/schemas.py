"""
Pydantic Schemas for HQR-GNF REST API.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    project: str
    version: str
    python_version: str
    timestamp: float


class AlgorithmInfo(BaseModel):
    id: str
    name: str
    type: str  # "Proposed" or "Baseline"
    order: str  # "Second-order" or "First-order"
    squares_condition_number: bool
    theoretical_complexity: str
    description: str


class BenchmarkInfo(BaseModel):
    id: str
    name: str
    description: str
    controllable_kappa: bool
    dimension_m: int
    dimension_n: int


class ExperimentRunRequest(BaseModel):
    algorithm: str = Field("HQR-GNF (Proposed)", description="Algorithm name")
    benchmark: str = Field("synthetic", description="synthetic, bvp_1d, or eit_2d")
    target_kappa: float = Field(1e8, description="Target Jacobian condition number for synthetic benchmark")
    max_iter: int = Field(60, description="Maximum iterations")
    noise_level: float = Field(1e-4, description="Measurement noise level")
    damping: float = Field(1e-8, description="Levenberg-Marquardt regularization damping")


class ExperimentRunResponse(BaseModel):
    algorithm: str
    benchmark: str
    success: bool
    status: str
    message: str
    iterations: int
    final_cost: float
    final_residual_norm: float
    final_grad_norm: float
    max_condition_number: float
    elapsed_time: float
    cost_history: List[float]
    grad_norm_history: List[float]
    time_history: List[float]
