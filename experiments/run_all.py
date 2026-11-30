"""
Complete Experiment Suite Execution Entry Point.

Runs:
1. Ill-conditioning sweep across kappa in [1e2, 1e14]
2. Physical inversion problems (1D BVP, 2D EIT)
3. Publication-quality figure generation
"""

import sys
import os
import time

# Ensure project root is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from experiments.runner import run_conditioning_sweep, run_physical_benchmarks
from experiments.plotter import (
    plot_conditioning_sweep,
    plot_convergence_curves,
    plot_physical_inversion,
)


def main():
    print("=================================================================")
    print("  HQR-GNF: AUTOMATED EXPERIMENTAL BENCHMARKING SUITE")
    print("=================================================================")
    start_total = time.perf_counter()

    # 1. Condition number sweep
    print("\n[Phase 1/3] Running Conditioning Sweep (kappa: 1e2 -> 1e14)...")
    df_sweep = run_conditioning_sweep(
        kappas=[1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14],
        max_iter=60,
    )
    print(f"Conditioning sweep completed with {len(df_sweep)} algorithm runs.")

    # 2. Physical inverse problems
    print("\n[Phase 2/3] Running Physical Inversion Benchmarks (1D BVP & 2D EIT)...")
    run_physical_benchmarks()
    print("Physical benchmarks completed.")

    # 3. Generate publication-ready figures
    print("\n[Phase 3/3] Generating Publication-Quality Figures...")
    plot_conditioning_sweep()
    plot_convergence_curves(target_kappa=1e8)
    plot_physical_inversion()
    print("Figures generated in 'experiments/figures/'.")

    total_time = time.perf_counter() - start_total
    print(f"\nAll experiments successfully completed in {total_time:.2f} seconds.")
    print("=================================================================")


if __name__ == "__main__":
    main()
