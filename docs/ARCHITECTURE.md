# System Architecture & Computational Pipeline

```mermaid
flowchart TD
    subgraph UI ["Layer 1: User & Presentation Layer"]
        Dashboard["Interactive Research Dashboard (Web UI)"]
        CLI["Command-Line Interface / Experiment Runner"]
    end

    subgraph API ["Layer 2: REST Application Layer (FastAPI)"]
        Router["FastAPI Application (main.py)"]
        HealthEndpoint["/health"]
        AlgoEndpoint["/api/algorithms"]
        BenchmarkEndpoint["/api/benchmarks"]
        RunEndpoint["/api/experiments/run"]
        ResultEndpoint["/api/results/{id}"]
    end

    subgraph ENGINE ["Layer 3: Core Research & Optimization Engine (hqr_gnf)"]
        HQR["HouseholderGaussNewton Optimizer"]
        QR_Kernel["Matrix-Free Householder QR Kernel"]
        BluesScaling["Wilkinson/Blue Dynamic Range Scaler"]
        LineSearch["Backward-Certified Armijo Backtracking"]
        ODEIntegrator["Continuous-Time Neural ODE Solver"]
    end

    subgraph BASELINES ["Layer 4: Baseline Algorithms"]
        LM_Cholesky["Levenberg-Marquardt (Normal Equations / Cholesky)"]
        GD_Armijo["Steepest Descent with Armijo (Doc 1)"]
        Polyak_HB["Polyak Heavy-Ball Momentum (Doc 1)"]
        Adam_Opt["ADAM Optimizer (Doc 1)"]
        SciPy_LM["SciPy least_squares (Benchmark)"]
    end

    subgraph TESTBED ["Layer 5: Benchmark & Inverse Problem Suite"]
        IllCond["Controllable Ill-Conditioned Suite (kappa: 10^2 - 10^15)"]
        BVP1D["1D Non-Linear Elliptic BVP Inverse Problem"]
        EIT2D["2D Electrical Impedance Tomography Reconstruction"]
    end

    subgraph STORAGE ["Layer 6: Persistence & Metrics Layer"]
        JSONLogs["Structured Experiment Runs (JSON/CSV)"]
        Plotter["Publication-Ready Vector Plots (Matplotlib)"]
    end

    Dashboard --> API
    CLI --> ENGINE
    CLI --> BASELINES
    API --> ENGINE
    API --> BASELINES
    ENGINE --> TESTBED
    BASELINES --> TESTBED
    ENGINE --> QR_Kernel
    QR_Kernel --> BluesScaling
    ENGINE --> LineSearch
    ENGINE --> ODEIntegrator
    CLI --> STORAGE
    API --> STORAGE
```

## Directory Organization
* `hqr_gnf/`: Core Python optimization package.
  * `householder.py`: Backward-stable Householder reflector implementation, matrix-free dyadic projections, and Blue's scaling.
  * `optimizer.py`: `HouseholderGaussNewton` class with Armijo backtracking and condition number tracking.
  * `dynamical_system.py`: Continuous-time ODE formulation mimicking GIAN Zeroing Neural Network dynamics.
  * `line_search.py`: Wilkinson backward-error certified Armijo line search.
* `benchmarks/`: Standardized non-linear least squares benchmarks.
  * `synthetic.py`: Synthetic non-linear systems with controllable singular value decay ($\kappa \in [10^2, 10^{15}]$).
  * `bvp_1d.py`: 1D Non-linear Elliptic Boundary Value Problem.
  * `eit_2d.py`: 2D Electrical Impedance Tomography simulation.
* `experiments/`: Experiment execution, ablation sweeps, and plot generation.
  * `runner.py`: Unified experiment harness.
  * `plotter.py`: Generates publication-ready figures.
* `api/`: Production FastAPI application.
* `ui/`: Interactive web dashboard.
* `tests/`: Comprehensive Pytest suite.
