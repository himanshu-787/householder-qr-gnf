"""
FastAPI REST Application for HQR-GNF Optimization Research Platform.
"""

import sys
import os
import time
import json
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Add project root to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from api.schemas import (
    HealthResponse,
    AlgorithmInfo,
    BenchmarkInfo,
    ExperimentRunRequest,
    ExperimentRunResponse,
)
from hqr_gnf.optimizer import HouseholderGaussNewton
from hqr_gnf.dynamical_system import ContinuousQRNeuralFlow
from hqr_gnf.baselines import (
    LevenbergMarquardtNormalEquations,
    SteepestDescentArmijo,
    PolyakHeavyBall,
    AdamOptimizer,
    SciPyLMWrapper,
)
from benchmarks.synthetic import IllConditionedNonlinearBenchmark
from benchmarks.bvp_1d import NonlinearEllipticBVP
from benchmarks.eit_2d import ElectricalImpedanceTomography2D

app = FastAPI(
    title="HQR-GNF Research Engine API",
    description="REST API for Backward-Stable Householder-QR Preconditioned Gauss-Newton Flow",
    version="0.1.0",
)

# Enable CORS for flexible dashboard development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Service health check endpoint."""
    return HealthResponse(
        status="healthy",
        project="HQR-GNF",
        version="0.1.0",
        python_version=sys.version.split()[0],
        timestamp=time.time(),
    )


@app.get("/api/info")
def project_info():
    """Return academic research metadata."""
    return {
        "title": "Backward-Stable Householder-QR Preconditioned Gauss-Newton Dynamical Systems for Severely Ill-Conditioned Non-Linear Inverse Problems",
        "short_name": "HQR-GNF",
        "author": "Himanshu",
        "institution": "Undergraduate CSE & GIAN IIT Indore Research Collaboration",
        "theoretical_foundation": [
            "University Coursework: Non-Convex Optimization (Normal equations condition squaring pathology)",
            "GIAN Advanced Course: IIT Indore (Householder reflectors, Wilkinson backward stability, ZNN/GNN dynamical systems)",
        ],
        "key_contributions": [
            "Eliminates condition number squaring kappa(J^T J) = kappa(J)^2 in non-linear least squares",
            "Matrix-free Householder projection in 4nm flops without forming explicit Q",
            "Wilkinson backward-error-certified Armijo line search",
            "Accurate convergence up to condition number kappa = 1e14",
        ],
    }


@app.get("/api/algorithms", response_model=List[AlgorithmInfo])
def list_algorithms():
    """List all available optimization algorithms with their mathematical properties."""
    return [
        AlgorithmInfo(
            id="hqr_gnf",
            name="HQR-GNF (Proposed)",
            type="Proposed",
            order="Second-order (Gauss-Newton)",
            squares_condition_number=False,
            theoretical_complexity="O(mn^2) flops; matrix-free 4nm projection",
            description="Decomposes J into Q1 * R_hat using Householder reflections. Solves R_hat * p = -c_hat. kappa(R_hat) == kappa(J).",
        ),
        AlgorithmInfo(
            id="continuous_ode",
            name="Continuous-ODE-Flow",
            type="Proposed",
            order="Continuous Dynamical System",
            squares_condition_number=False,
            theoretical_complexity="Adaptive RK45 integration of dot{x} = -R_hat^{-1} Q1^T r",
            description="Recurrent neural network formulation directly implementing continuous GIAN ZNN/GNN dynamics.",
        ),
        AlgorithmInfo(
            id="lm_normal",
            name="LM-NormalEquations",
            type="Baseline",
            order="Second-order (Normal Equations)",
            squares_condition_number=True,
            theoretical_complexity="O(mn^2 + n^3) flops; Cholesky solve on J^T J",
            description="Classical Levenberg-Marquardt. Forms J^T J, squaring condition number to kappa(J)^2. Stalls for kappa >= 1e8.",
        ),
        AlgorithmInfo(
            id="sd_armijo",
            name="SteepestDescent-Armijo",
            type="Baseline",
            order="First-order",
            squares_condition_number=False,
            theoretical_complexity="O(mn) flops per gradient step",
            description="Steepest descent with Armijo backtracking from university lecture notes. Suffers from perpendicular zig-zagging.",
        ),
        AlgorithmInfo(
            id="polyak",
            name="Polyak-Momentum",
            type="Baseline",
            order="First-order with Momentum",
            squares_condition_number=False,
            theoretical_complexity="O(mn) flops per step",
            description="Heavy-ball momentum method from university notes. Mitigates memoryless oscillation.",
        ),
        AlgorithmInfo(
            id="adam",
            name="ADAM",
            type="Baseline",
            order="First-order Adaptive",
            squares_condition_number=False,
            theoretical_complexity="O(mn) flops per step",
            description="Adaptive moment estimation optimizer from data science coursework.",
        ),
        AlgorithmInfo(
            id="scipy_lm",
            name="SciPy-LM",
            type="Baseline",
            order="Second-order (SciPy)",
            squares_condition_number=True,
            theoretical_complexity="SciPy standard C implementation",
            description="Standard library implementation of Levenberg-Marquardt (scipy.optimize.least_squares).",
        ),
    ]


@app.get("/api/benchmarks", response_model=List[BenchmarkInfo])
def list_benchmarks():
    """List available benchmark problems."""
    return [
        BenchmarkInfo(
            id="synthetic",
            name="Controllable Ill-Conditioned Non-Linear Benchmark",
            description="Non-linear system with exact geometric singular value decay controlling condition number from 1e2 up to 1e15.",
            controllable_kappa=True,
            dimension_m=40,
            dimension_n=15,
        ),
        BenchmarkInfo(
            id="bvp_1d",
            name="1D Elliptic BVP Inverse Problem",
            description="Diffusion coefficient parameter estimation for non-linear boundary value problem -d/ds(a(s) du/ds) + u^3 = g(s).",
            controllable_kappa=False,
            dimension_m=38,
            dimension_n=10,
        ),
        BenchmarkInfo(
            id="eit_2d",
            name="2D Electrical Impedance Tomography",
            description="Reconstructing interior conductivity anomalies on a 2D circular disc from 16 boundary voltage channels.",
            controllable_kappa=False,
            dimension_m=16,
            dimension_n=12,
        ),
    ]


@app.post("/api/experiments/run", response_model=ExperimentRunResponse)
def run_experiment(req: ExperimentRunRequest):
    """Execute an optimization experiment on-demand."""
    # 1. Instantiate benchmark
    if req.benchmark == "synthetic":
        problem = IllConditionedNonlinearBenchmark(
            target_kappa=req.target_kappa,
            noise_level=req.noise_level,
            seed=42,
        )
        y_obs = problem.y_noisy
        jac = problem.jacobian
    elif req.benchmark == "bvp_1d":
        problem = NonlinearEllipticBVP(
            noise_level=req.noise_level,
            seed=42,
        )
        y_obs = problem.u_noisy
        jac = None
    elif req.benchmark == "eit_2d":
        problem = ElectricalImpedanceTomography2D(
            noise_level=req.noise_level,
            seed=42,
        )
        y_obs = problem.v_noisy
        jac = problem.jacobian
    else:
        raise HTTPException(status_code=400, detail=f"Unknown benchmark: {req.benchmark}")

    x0 = problem.get_initial_guess()

    # 2. Instantiate optimizer
    algo_str = req.algorithm.lower()
    if "hqr" in algo_str or "proposed" in algo_str:
        opt = HouseholderGaussNewton(max_iter=req.max_iter, damping=req.damping)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    elif "ode" in algo_str or "continuous" in algo_str:
        opt = ContinuousQRNeuralFlow(t_span=15.0, damping=req.damping)
        res = opt.solve(problem.F, x0, y_obs, jac=jac)
    elif "lm" in algo_str or "normal" in algo_str:
        opt = LevenbergMarquardtNormalEquations(max_iter=req.max_iter)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    elif "steepest" in algo_str or "armijo" in algo_str:
        opt = SteepestDescentArmijo(max_iter=req.max_iter)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    elif "polyak" in algo_str or "momentum" in algo_str:
        opt = PolyakHeavyBall(max_iter=req.max_iter)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    elif "adam" in algo_str:
        opt = AdamOptimizer(max_iter=req.max_iter)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    elif "scipy" in algo_str:
        opt = SciPyLMWrapper(max_iter=req.max_iter)
        res = opt.minimize(problem.F, x0, y_obs, jac=jac)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown algorithm: {req.algorithm}")

    return ExperimentRunResponse(
        algorithm=req.algorithm,
        benchmark=req.benchmark,
        success=bool(res.success),
        status=res.status,
        message=res.message,
        iterations=res.nit,
        final_cost=float(res.final_cost),
        final_residual_norm=float(res.final_residual_norm),
        final_grad_norm=float(res.final_grad_norm),
        max_condition_number=float(res.max_condition_number),
        elapsed_time=float(res.elapsed_time),
        cost_history=[float(c) for c in res.cost_history],
        grad_norm_history=[float(g) for g in res.grad_norm_history],
        time_history=[float(t) for t in res.time_history],
    )


@app.get("/api/results/sweep")
def get_sweep_results():
    """Retrieve precomputed condition number sweep results."""
    json_path = os.path.join(project_root, "experiments", "logs", "conditioning_sweep.json")
    if not os.path.exists(json_path):
        return JSONResponse(content=[], status_code=200)
    with open(json_path, "r") as f:
        data = json.load(f)
    return data


# Mount web dashboard if UI directory exists
ui_dir = os.path.join(project_root, "ui")
if os.path.exists(ui_dir):
    app.mount("/static", StaticFiles(directory=ui_dir), name="static")

    @app.get("/")
    def serve_dashboard():
        return FileResponse(os.path.join(ui_dir, "index.html"))
