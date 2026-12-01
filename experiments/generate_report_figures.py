"""
Generate crisp vector PDF figures from verified experiment logs
directly into report_project/figures/graphs/ for LaTeX inclusion.
"""

import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.bvp_1d import NonlinearEllipticBVP
from benchmarks.eit_2d import ElectricalImpedanceTomography2D
from hqr_gnf.optimizer import HouseholderGaussNewton
from hqr_gnf.baselines import LevenbergMarquardtNormalEquations

LOGS_DIR = os.path.join(PROJECT_ROOT, "experiments", "logs")
OUT_DIR = os.path.join(PROJECT_ROOT, "report_project", "figures", "graphs")


def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.2,
        "lines.linewidth": 1.8,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def gen_conditioning_sweep():
    df = pd.read_csv(os.path.join(LOGS_DIR, "conditioning_sweep.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    algos = df["algorithm"].unique()
    markers = ["o", "s", "^", "v", "D", "<", ">"]
    colors = ["#0284c7", "#16a34a", "#dc2626", "#9333ea", "#ea580c", "#db2777", "#475569"]

    for i, algo in enumerate(algos):
        sub = df[df["algorithm"] == algo].sort_values("target_kappa")
        ax1.loglog(sub["target_kappa"], np.clip(sub["final_residual_norm"], 1e-16, 1e6),
                   marker=markers[i % len(markers)], markersize=5, color=colors[i % len(colors)], label=algo)
        ax2.semilogx(sub["target_kappa"], sub["elapsed_time"],
                     marker=markers[i % len(markers)], markersize=5, color=colors[i % len(colors)], label=algo)

    ax1.axvline(x=1e8, color="#b91c1c", linestyle=":", linewidth=1.5, label=r"Critical Threshold ($\kappa^2 = 10^{16}$)")
    ax1.set_xlabel(r"Target Jacobian Condition Number $\kappa(J)$")
    ax1.set_ylabel(r"Final Residual Norm $\|F(x) - y^\delta\|_2$")
    ax1.set_title(r"(a) Residual Norm Resilience vs. $\kappa(J)$")
    ax1.grid(True)
    ax1.legend(loc="center left", fontsize=7.5, framealpha=0.92)

    ax2.set_xlabel(r"Target Jacobian Condition Number $\kappa(J)$")
    ax2.set_ylabel("Wall-Clock Time (s)")
    ax2.set_title("(b) Execution Time Scaling")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "conditioning_sweep.pdf"), bbox_inches="tight")
    plt.close()


def gen_convergence_comparison():
    with open(os.path.join(LOGS_DIR, "conditioning_sweep.json"), "r") as f:
        data = json.load(f)
    filtered = [d for d in data if abs(d.get("target_kappa", 0) - 1e8) < 1.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for d in filtered:
        algo = d["algorithm"]
        costs = d.get("cost_history", [])
        grads = d.get("grad_norm_history", [])
        if len(costs) > 1:
            ax1.semilogy(costs, label=algo)
        if len(grads) > 1:
            ax2.semilogy(grads, label=algo)

    ax1.set_xlabel("Iteration Index $k$")
    ax1.set_ylabel(r"Objective Value $f(x_k)$")
    ax1.set_title(r"(a) Objective Decay ($\kappa = 10^8$)")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.92)

    ax2.set_xlabel("Iteration Index $k$")
    ax2.set_ylabel(r"Gradient Norm $\|\nabla f(x_k)\|_2$")
    ax2.set_title(r"(b) Stationarity Gradient Decay ($\kappa = 10^8$)")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=8, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "convergence_comparison.pdf"), bbox_inches="tight")
    plt.close()


def gen_physical_inversion():
    bvp = NonlinearEllipticBVP(num_grid=40, num_params=10, seed=42)
    hqr = HouseholderGaussNewton(max_iter=60)
    lm = LevenbergMarquardtNormalEquations(max_iter=60)
    res_hqr = hqr.minimize(bvp.F, bvp.get_initial_guess(), bvp.u_noisy)
    res_lm = lm.minimize(bvp.F, bvp.get_initial_guess(), bvp.u_noisy)

    s_eval = np.linspace(0, 1, 100)
    a_true = bvp._eval_a(bvp.x_true, s_eval)
    a_hqr = bvp._eval_a(res_hqr.x, s_eval)
    a_lm = bvp._eval_a(res_lm.x, s_eval)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax1.plot(s_eval, a_true, "k-", linewidth=2.2, label=r"Ground Truth $a(s)$")
    ax1.plot(s_eval, a_hqr, color="#0284c7", linestyle="--", linewidth=1.9, label="HQR-GNF (Proposed)")
    ax1.plot(s_eval, a_lm, color="#dc2626", linestyle=":", linewidth=1.9, label="LM-NormalEquations")
    ax1.set_xlabel(r"Spatial Coordinate $s \in [0, 1]$")
    ax1.set_ylabel(r"Diffusion Coefficient $a(s)$")
    ax1.set_title("(a) 1D Elliptic BVP Diffusion Recovery")
    ax1.grid(True)
    ax1.legend(framealpha=0.92)

    eit = ElectricalImpedanceTomography2D(num_electrodes=16, num_params=12, seed=42)
    res_eit_hqr = hqr.minimize(eit.F, eit.get_initial_guess(), eit.v_noisy, jac=eit.jacobian)
    res_eit_lm = lm.minimize(eit.F, eit.get_initial_guess(), eit.v_noisy, jac=eit.jacobian)
    elec_idx = np.arange(1, eit.num_electrodes + 1)

    ax2.plot(elec_idx, eit.v_true, "k-o", markersize=4.5, label="Clean Voltages")
    ax2.plot(elec_idx, eit.F(res_eit_hqr.x), color="#0284c7", linestyle="--", marker="s", markersize=4.5, label="HQR-GNF Fit")
    ax2.plot(elec_idx, eit.F(res_eit_lm.x), color="#dc2626", linestyle=":", marker="^", markersize=4.5, label="LM-NormalEquations Fit")
    ax2.set_xlabel("Electrode Channel Index")
    ax2.set_ylabel("Boundary Potential (V)")
    ax2.set_title("(b) 2D EIT Boundary Potential Fitting")
    ax2.grid(True)
    ax2.legend(framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "physical_inversion.pdf"), bbox_inches="tight")
    plt.close()


def gen_ablation_plots():
    df_cond = pd.read_csv(os.path.join(LOGS_DIR, "ablation_condition_squaring.csv"))
    df_scale = pd.read_csv(os.path.join(LOGS_DIR, "ablation_matrix_free_scaling.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ax1.loglog(df_cond["kappa"], df_cond["rel_err_normal_eq"], "r-^", markersize=5.5,
               label=r"Normal Equations ($\mathcal{O}(\kappa^2 \epsilon_{\mathrm{mach}})$)")
    ax1.loglog(df_cond["kappa"], df_cond["rel_err_householder_qr"], color="#0284c7", marker="o", markersize=5.5,
               label=r"Householder QR ($\mathcal{O}(\kappa \epsilon_{\mathrm{mach}})$)")
    ax1.axhline(y=1.0, color="#64748b", linestyle="--", linewidth=1.2, label="100% Relative Error (Total Failure)")
    ax1.axvline(x=1e8, color="#b91c1c", linestyle=":", linewidth=1.3, label=r"Critical Threshold ($\kappa = 10^8$)")
    ax1.set_xlabel(r"Matrix Condition Number $\kappa(A)$")
    ax1.set_ylabel(r"Relative Solution Error $\|\hat{x} - x_{\mathrm{true}}\|_2 / \|x_{\mathrm{true}}\|_2$")
    ax1.set_title("(a) Condition-Squaring Breakdown Analysis")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    ax2.loglog(df_scale["m"], df_scale["time_explicit_q_ms"], "r-s", markersize=5.5,
               label=r"Explicit $Q \in \mathbb{R}^{m\times m}$ Construction")
    ax2.loglog(df_scale["m"], df_scale["time_matrix_free_ms"], color="#16a34a", marker="o", markersize=5.5,
               label=r"Matrix-Free Reflectors ($4mn$ Flops)")
    ax2.set_xlabel(r"Row Dimension $m$ ($n = 20$)")
    ax2.set_ylabel("Projection Wall-Clock Time (ms)")
    ax2.set_title(r"(b) Matrix-Free $Q^T b$ Projection Scaling")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ablation_analysis.pdf"), bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_style()
    gen_conditioning_sweep()
    gen_convergence_comparison()
    gen_physical_inversion()
    gen_ablation_plots()
    print("Vector PDF figures generated in:", OUT_DIR)


if __name__ == "__main__":
    main()
