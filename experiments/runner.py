"""
Automated Experiment Execution & Benchmark Runner.

Executes reproducible comparisons across all algorithms and benchmarks,
logging metrics in structured JSON and CSV formats.
"""

from typing import Dict, List, Any
import json
import os
import time
import pandas as pd
import numpy as np

from hqr_gnf.optimizer import HouseholderGaussNewton, OptimizationResult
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


def get_all_algorithms(max_iter: int = 100) -> Dict[str, Any]:
    """Instantiate all candidate and baseline optimizers."""
    return {
        "HQR-GNF (Proposed)": HouseholderGaussNewton(tol_grad=1e-6, max_iter=max_iter),
        "Continuous-ODE-Flow": ContinuousQRNeuralFlow(t_span=15.0, tol_grad=1e-5),
        "LM-NormalEquations": LevenbergMarquardtNormalEquations(tol_grad=1e-6, max_iter=max_iter),
        "SteepestDescent-Armijo": SteepestDescentArmijo(tol_grad=1e-6, max_iter=max_iter),
        "Polyak-Momentum": PolyakHeavyBall(lr=1e-2, beta=0.85, tol_grad=1e-6, max_iter=max_iter),
        "ADAM": AdamOptimizer(lr=2e-2, tol_grad=1e-6, max_iter=max_iter),
        "SciPy-LM": SciPyLMWrapper(tol=1e-6, max_iter=max_iter),
    }


def run_single_experiment(
    algo_name: str,
    optimizer: Any,
    benchmark_problem: Any,
) -> Dict[str, Any]:
    """Execute a single optimizer on a benchmark problem."""
    x0 = benchmark_problem.get_initial_guess()
    
    # Handle both callable and explicit jacobian
    jac = getattr(benchmark_problem, "jacobian", None)
    
    start_t = time.perf_counter()
    if hasattr(optimizer, "solve"):
        res: OptimizationResult = optimizer.solve(
            F=benchmark_problem.F,
            x0=x0,
            y=getattr(benchmark_problem, "y_noisy", getattr(benchmark_problem, "u_noisy", getattr(benchmark_problem, "v_noisy", None))),
            jac=jac,
        )
    else:
        res: OptimizationResult = optimizer.minimize(
            F=benchmark_problem.F,
            x0=x0,
            y=getattr(benchmark_problem, "y_noisy", getattr(benchmark_problem, "u_noisy", getattr(benchmark_problem, "v_noisy", None))),
            jac=jac,
        )
    elapsed = time.perf_counter() - start_t

    return {
        "algorithm": algo_name,
        "success": bool(res.success),
        "status": res.status,
        "message": res.message,
        "iterations": res.nit,
        "final_cost": float(res.final_cost),
        "final_residual_norm": float(res.final_residual_norm),
        "final_grad_norm": float(res.final_grad_norm),
        "max_condition_number": float(res.max_condition_number),
        "elapsed_time": float(elapsed),
        "cost_history": [float(c) for c in res.cost_history],
        "grad_norm_history": [float(g) for g in res.grad_norm_history],
        "time_history": [float(t) for t in res.time_history],
    }


def run_conditioning_sweep(
    kappas: List[float] = [1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14],
    max_iter: int = 80,
    output_dir: str = "experiments/logs",
) -> pd.DataFrame:
    """
    Run sweep across condition numbers to evaluate breakdown points.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for kappa in kappas:
        problem = IllConditionedNonlinearBenchmark(target_kappa=kappa, seed=42)
        algorithms = get_all_algorithms(max_iter=max_iter)

        for name, opt in algorithms.items():
            record = run_single_experiment(name, opt, problem)
            record["target_kappa"] = kappa
            results.append(record)

    df = pd.DataFrame(results)
    
    # Save CSV and JSON
    csv_path = os.path.join(output_dir, "conditioning_sweep.csv")
    json_path = os.path.join(output_dir, "conditioning_sweep.json")
    
    # Drop lists for clean CSV summary
    summary_cols = [
        "target_kappa", "algorithm", "success", "status", "iterations",
        "final_cost", "final_residual_norm", "final_grad_norm", "elapsed_time"
    ]
    df[summary_cols].to_csv(csv_path, index=False)
    
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    return df


def run_physical_benchmarks(
    output_dir: str = "experiments/logs",
) -> Dict[str, Any]:
    """
    Run all algorithms on 1D BVP and 2D EIT inverse problems.
    """
    os.makedirs(output_dir, exist_ok=True)
    benchmarks = {
        "1D_Nonlinear_BVP": NonlinearEllipticBVP(num_grid=40, num_params=10, seed=42),
        "2D_EIT_Reconstruction": ElectricalImpedanceTomography2D(num_electrodes=16, num_params=12, seed=42),
    }

    all_results = {}
    for b_name, b_obj in benchmarks.items():
        all_results[b_name] = {}
        algos = get_all_algorithms(max_iter=60)
        for a_name, opt in algos.items():
            res = run_single_experiment(a_name, opt, b_obj)
            all_results[b_name][a_name] = res

    out_file = os.path.join(output_dir, "physical_benchmarks.json")
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)

    return all_results
