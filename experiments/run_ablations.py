"""
Reproducible Ablation & Numerical Stability Experiments for HQR-GNF.

Generates real empirical data for:
1. Undamped Normal Equations vs. Householder QR condition-squaring breakdown.
2. Matrix-Free Q^T r Projection vs. Explicit Q Matrix scaling with m.
3. Armijo Backtracking parameter sensitivity (c_1, tau).
"""

import json
import os
import sys
import time
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hqr_gnf.householder import householder_qr, apply_q_transpose, back_substitution
from hqr_gnf.optimizer import HouseholderGaussNewton
from benchmarks.synthetic import IllConditionedNonlinearBenchmark


def ablation_condition_squaring(output_dir: str) -> pd.DataFrame:
    """
    Compare undamped Normal Equations solve (A^T A x = A^T b) vs.
    Householder QR solve (R_hat x = Q_1^T b) across kappa in [1e2, 1e14].
    Demonstrates exact IEEE-754 double-precision breakdown at kappa >= 1e8.
    """
    kappas = [1e2, 1e4, 1e6, 1e7, 1e8, 1e9, 1e10, 1e12, 1e14]
    rows = []
    rng = np.random.RandomState(42)
    m, n = 60, 15
    U, _ = np.linalg.qr(rng.randn(m, n))
    V, _ = np.linalg.qr(rng.randn(n, n))
    x_true = rng.uniform(-1.0, 1.0, size=n)

    for kappa in kappas:
        s = 1.0 * (1.0 / kappa) ** np.linspace(0.0, 1.0, n)
        A = U @ np.diag(s) @ V.T
        b = A @ x_true  # Consistent system: exact minimum norm residual = 0

        # 1. Normal Equations
        ATA = A.T @ A
        ATb = A.T @ b
        try:
            x_ne = np.linalg.solve(ATA, ATb)
            err_ne = float(np.linalg.norm(x_ne - x_true) / np.linalg.norm(x_true))
            res_ne = float(np.linalg.norm(A @ x_ne - b))
            status_ne = "solved"
        except np.linalg.LinAlgError:
            err_ne = float("nan")
            res_ne = float("nan")
            status_ne = "singular"

        # 2. Householder QR
        R_hat, reflectors, gammas = householder_qr(A)
        c = apply_q_transpose(reflectors, gammas, b)
        x_qr = back_substitution(R_hat, c[:n])
        err_qr = float(np.linalg.norm(x_qr - x_true) / np.linalg.norm(x_true))
        res_qr = float(np.linalg.norm(A @ x_qr - b))

        rows.append({
            "kappa": kappa,
            "rel_err_normal_eq": err_ne,
            "rel_err_householder_qr": err_qr,
            "res_normal_eq": res_ne,
            "res_householder_qr": res_qr,
            "status_normal_eq": status_ne,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "ablation_condition_squaring.csv"), index=False)
    return df


def ablation_matrix_free_scaling(output_dir: str) -> pd.DataFrame:
    """
    Compare wall-clock time and memory footprint of matrix-free apply_q_transpose
    versus forming explicit m x m orthogonal matrix Q and multiplying Q.T @ b.
    """
    m_values = [50, 100, 250, 500, 1000, 2000]
    n = 20
    rows = []
    rng = np.random.RandomState(42)

    for m in m_values:
        A = rng.randn(m, n)
        b = rng.randn(m)
        _, reflectors, gammas = householder_qr(A)

        # Matrix-free timing (average over 20 runs)
        t0 = time.perf_counter()
        for _ in range(20):
            c_mf = apply_q_transpose(reflectors, gammas, b)
        t_mf = (time.perf_counter() - t0) / 20.0

        # Explicit Q formation + multiplication timing (average over 5 runs)
        t0 = time.perf_counter()
        repeats = 5 if m <= 1000 else 2
        for _ in range(repeats):
            Q = np.eye(m)
            for j in range(n):
                u = reflectors[j]
                gamma = gammas[j]
                if gamma != 0.0:
                    Q[:, j:m] -= gamma * np.outer(Q[:, j:m] @ u, u)
            c_exp = Q.T @ b
        t_exp = (time.perf_counter() - t0) / repeats

        diff = float(np.linalg.norm(c_mf - c_exp))
        mem_mf_kb = (sum(u.nbytes for u in reflectors)) / 1024.0
        mem_exp_kb = (m * m * 8) / 1024.0

        rows.append({
            "m": m,
            "n": n,
            "time_matrix_free_ms": t_mf * 1000.0,
            "time_explicit_q_ms": t_exp * 1000.0,
            "speedup": t_exp / max(t_mf, 1e-12),
            "memory_matrix_free_kb": mem_mf_kb,
            "memory_explicit_q_kb": mem_exp_kb,
            "numerical_diff": diff,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "ablation_matrix_free_scaling.csv"), index=False)
    return df


def ablation_armijo_sensitivity(output_dir: str) -> pd.DataFrame:
    """
    Evaluate sensitivity of HQR-GNF to Armijo parameters (c_1, tau)
    on IllConditionedNonlinearBenchmark (kappa = 1e8, noise = 1e-4).
    """
    problem = IllConditionedNonlinearBenchmark(target_kappa=1e8, noise_level=1e-4, seed=42)
    x0 = problem.get_initial_guess()

    c1_vals = [1e-5, 1e-4, 1e-2, 1e-1]
    tau_vals = [0.2, 0.5, 0.8]
    rows = []

    for c1 in c1_vals:
        for tau in tau_vals:
            opt = HouseholderGaussNewton(tol_grad=1e-6, max_iter=60, c_1=c1, tau=tau)
            res = opt.minimize(problem.F, x0, problem.y_noisy, jac=problem.jacobian)
            rows.append({
                "c_1": c1,
                "tau": tau,
                "success": bool(res.success),
                "iterations": int(res.nit),
                "nfev": int(res.nfev),
                "final_residual_norm": float(res.final_residual_norm),
                "final_grad_norm": float(res.final_grad_norm),
                "elapsed_time_ms": float(res.elapsed_time * 1000.0),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "ablation_armijo_sensitivity.csv"), index=False)
    return df


def main():
    out_dir = os.path.join(PROJECT_ROOT, "experiments", "logs")
    os.makedirs(out_dir, exist_ok=True)
    print("Running Ablation 1: Condition Squaring (Normal Eq vs Householder QR)...")
    df1 = ablation_condition_squaring(out_dir)
    print(df1.to_string(index=False))

    print("\nRunning Ablation 2: Matrix-Free vs Explicit Q Scaling...")
    df2 = ablation_matrix_free_scaling(out_dir)
    print(df2.to_string(index=False))

    print("\nRunning Ablation 3: Armijo Parameter Sensitivity...")
    df3 = ablation_armijo_sensitivity(out_dir)
    print(df3.to_string(index=False))


if __name__ == "__main__":
    main()
