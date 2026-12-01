"""
Publication-Quality Figure Generation for Optimization Research Paper.

Generates:
1. convergence_comparison.png
2. conditioning_sweep.png
3. bvp_solution.png
4. eit_solution.png
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def set_publication_style():
    """Configure matplotlib with clean publication aesthetic."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "lines.linewidth": 2.0,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def plot_conditioning_sweep(
    csv_path: str = "experiments/logs/conditioning_sweep.csv",
    output_dir: str = "experiments/figures",
):
    """Plot target condition number vs final residual norm."""
    set_publication_style()
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(csv_path):
        return

    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    algos = df["algorithm"].unique()
    markers = ["o", "s", "^", "v", "D", "<", ">"]
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]

    for i, algo in enumerate(algos):
        sub = df[df["algorithm"] == algo].sort_values("target_kappa")
        kappas = sub["target_kappa"].values
        res_norms = sub["final_residual_norm"].values
        elapsed = sub["elapsed_time"].values

        ax1.loglog(
            kappas,
            np.clip(res_norms, 1e-16, 1e6),
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            label=algo,
        )

        ax2.semilogx(
            kappas,
            elapsed,
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            label=algo,
        )

    # Threshold where normal equations square double-precision condition:
    ax1.axvline(x=1e8, color="red", linestyle=":", label=r"Normal Eq. Critical Threshold ($\kappa^2 = 10^{16}$)")
    ax1.set_xlabel(r"Target Jacobian Condition Number $\kappa(J)$")
    ax1.set_ylabel(r"Final Residual Norm $\|F(x) - y\|_2$")
    ax1.set_title("(a) Accuracy Resilience vs. Ill-Conditioning")
    ax1.grid(True)
    ax1.legend(loc="upper left", framealpha=0.9)

    ax2.set_xlabel(r"Target Jacobian Condition Number $\kappa(J)$")
    ax2.set_ylabel("Execution Time (seconds)")
    ax2.set_title("(b) Wall-Clock Computation Time")
    ax2.grid(True)
    ax2.legend(loc="upper left", framealpha=0.9)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "conditioning_sweep.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_convergence_curves(
    json_path: str = "experiments/logs/conditioning_sweep.json",
    target_kappa: float = 1e8,
    output_dir: str = "experiments/figures",
):
    """Plot convergence trajectories at specific ill-conditioned level."""
    set_publication_style()
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(json_path):
        return

    with open(json_path, "r") as f:
        data = json.load(f)

    # Filter for selected kappa
    filtered = [d for d in data if abs(d.get("target_kappa", 0) - target_kappa) < 1.0]
    if not filtered:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for d in filtered:
        algo = d["algorithm"]
        costs = d.get("cost_history", [])
        grads = d.get("grad_norm_history", [])

        if costs:
            ax1.semilogy(costs, label=algo)
        if grads:
            ax2.semilogy(grads, label=algo)

    ax1.set_xlabel("Iteration Index $k$")
    ax1.set_ylabel("Objective Value $f(x_k)$")
    ax1.set_title(rf"(a) Objective Cost Decay ($\kappa = {target_kappa:.0e}$)")
    ax1.grid(True)
    ax1.legend(loc="upper right", framealpha=0.9)

    ax2.set_xlabel("Iteration Index $k$")
    ax2.set_ylabel(r"Gradient Norm $\|\nabla f(x_k)\|_2$")
    ax2.set_title(rf"(b) Stationarity Gradient Decay ($\kappa = {target_kappa:.0e}$)")
    ax2.grid(True)
    ax2.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "convergence_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_physical_inversion(
    output_dir: str = "experiments/figures",
):
    """Plot 1D BVP and 2D EIT reconstruction comparisons."""
    set_publication_style()
    os.makedirs(output_dir, exist_ok=True)

    from benchmarks.bvp_1d import NonlinearEllipticBVP
    from benchmarks.eit_2d import ElectricalImpedanceTomography2D
    from hqr_gnf.optimizer import HouseholderGaussNewton
    from hqr_gnf.baselines import LevenbergMarquardtNormalEquations

    # 1D BVP Plot
    bvp = NonlinearEllipticBVP(num_grid=40, num_params=10, seed=42)
    hqr = HouseholderGaussNewton(max_iter=60)
    lm = LevenbergMarquardtNormalEquations(max_iter=60)

    res_hqr = hqr.minimize(bvp.F, bvp.get_initial_guess(), bvp.u_noisy)
    res_lm = lm.minimize(bvp.F, bvp.get_initial_guess(), bvp.u_noisy)

    s_eval = np.linspace(0, 1, 100)
    a_true = bvp._eval_a(bvp.x_true, s_eval)
    a_hqr = bvp._eval_a(res_hqr.x, s_eval)
    a_lm = bvp._eval_a(res_lm.x, s_eval)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    ax1.plot(s_eval, a_true, "k-", linewidth=2.5, label="Ground Truth $a(s)$")
    ax1.plot(s_eval, a_hqr, "b--", linewidth=2.0, label="HQR-GNF (Proposed)")
    ax1.plot(s_eval, a_lm, "r:", linewidth=2.0, label="LM Normal Equations")
    ax1.set_xlabel(r"Spatial Coordinate $s \in [0, 1]$")
    ax1.set_ylabel("Diffusion Coefficient $a(s)$")
    ax1.set_title("(a) 1D Elliptic BVP Diffusion Recovery")
    ax1.grid(True)
    ax1.legend()

    # 2D EIT Plot
    eit = ElectricalImpedanceTomography2D(num_electrodes=16, num_params=12, seed=42)
    res_eit_hqr = hqr.minimize(eit.F, eit.get_initial_guess(), eit.v_noisy, jac=eit.jacobian)
    res_eit_lm = lm.minimize(eit.F, eit.get_initial_guess(), eit.v_noisy, jac=eit.jacobian)

    elec_idx = np.arange(1, eit.num_electrodes + 1)
    ax2.plot(elec_idx, eit.v_true, "k-o", label="Clean Voltages")
    ax2.plot(elec_idx, eit.F(res_eit_hqr.x), "b--s", label="HQR-GNF Fit")
    ax2.plot(elec_idx, eit.F(res_eit_lm.x), "r:^", label="LM Fit")
    ax2.set_xlabel("Electrode Channel Index")
    ax2.set_ylabel("Measured Potential (V)")
    ax2.set_title("(b) 2D EIT Boundary Potential Fitting")
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "physical_inversion.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
