# HQR-GNF: Householder-QR Preconditioned Gauss-Newton Flow

An academic research software platform developing **Backward-Stable Householder-QR Preconditioned Gauss-Newton Dynamical Systems for Severely Ill-Conditioned Non-Linear Inverse Problems**.

Developed as an undergraduate research investigation at the interface of **Non-Convex Optimization** coursework and the **GIAN Advanced Course on Solving Linear Systems and Computing Generalized Inverses Using Recurrent Neural Networks** (conducted at IIT Indore).

---

## 1. Abstract & Motivation

Non-linear least squares optimization problems:
$$\min_{x \in \mathbb{R}^n} \frac{1}{2} \|F(x) - y\|_2^2, \quad F: \mathbb{R}^n \to \mathbb{R}^m, \; m \ge n$$
frequently encounter extreme ill-conditioning in scientific computing, boundary-value inverse problems, and deep representation learning ($\kappa(J) \ge 10^7$).

### The Normal Equations Bottleneck
Classical second-order methods (Gauss-Newton, Levenberg-Marquardt) solve the linearized subproblem via the Normal Equations:
$$(J_k^T J_k) p_k = -J_k^T r_k$$
This squares the condition number:
$$\kappa(J_k^T J_k) = (\kappa(J_k))^2$$
When $\kappa(J_k) = 10^8$, $\kappa(J_k^T J_k) = 10^{16}$, exhausting standard IEEE-754 double precision floating-point arithmetic and causing numerical stagnation, singular matrix faults, or false step acceptance.

### The HQR-GNF Solution
HQR-GNF decomposes the Jacobian $J(x_k) = Q_{k,1} \hat{R}_k$ using Householder reflections:
1. **Condition Number Preservation**: $\kappa(\hat{R}_k) = \kappa(J(x_k))$. The condition number is never squared.
2. **Matrix-Free Projection**: Residual projection $c = Q^T r$ is evaluated in $4nm$ operations without instantiating explicit $m \times m$ matrix $Q$.
3. **Continuous-Time Neural ODE**: Formulates an energy-dissipative state-space dynamical system $\dot{x}(t) = -\hat{R}(x)^{-1} Q_1(x)^T r(x)$ ensuring monotonic Lyapunov decrease:
   $$\frac{d\mathcal{V}}{dt} = -\|Q_1(x)^T r(x)\|_2^2 \le 0$$
4. **Wilkinson Backward-Error Certified Line Search**: Armijo backtracking with machine-precision roundoff thresholds.

---

## 2. Repository Layout

```
householder-qr-gnf/
├── hqr_gnf/               # Core numerical optimization package
│   ├── householder.py     # Householder QR, Blue's scaling, matrix-free products
│   ├── optimizer.py       # HouseholderGaussNewton optimizer
│   ├── dynamical_system.py# Continuous-time neural ODE integrator
│   ├── line_search.py     # Backward-certified Armijo backtracking
│   └── baselines.py       # LM Normal Equations, Steepest Descent, Polyak, ADAM
├── benchmarks/            # Benchmark problem testbeds
│   ├── synthetic.py       # Controllable ill-conditioned benchmark (kappa: 1e2 - 1e15)
│   ├── bvp_1d.py          # 1D Non-Linear Elliptic BVP Inverse Problem
│   └── eit_2d.py          # 2D Electrical Impedance Tomography Reconstruction
├── experiments/           # Automated benchmarking & visualization
│   ├── runner.py          # Experiment harness across 49 parameter configurations
│   ├── plotter.py         # Publication-grade vector figure generation
│   ├── run_all.py         # One-click execution CLI
│   ├── logs/              # Structured CSV and JSON logs
│   └── figures/           # Publication figures (PNG/PDF)
├── api/                   # Production FastAPI REST backend
│   ├── main.py            # API endpoints & static dashboard mount
│   └── schemas.py         # Pydantic request/response models
├── ui/                    # Interactive web dashboard (Tailwind + KaTeX + Plotly)
├── tests/                 # Comprehensive test suite (21 unit & math tests)
├── docs/                  # Mathematical specifications & architecture docs
├── Dockerfile             # Container configuration
└── docker-compose.yml     # Multi-service container orchestration
```

---

## 3. Quickstart & Installation

### Local Setup (Windows PowerShell / Linux / macOS)

```bash
# Clone and enter directory
cd householder-qr-gnf

# Create virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .
```

### Run Tests
```bash
pytest -v
```
All 21 unit and mathematical validation tests should pass.

### Run Experimental Benchmarking Suite
```bash
python experiments/run_all.py
```
This executes the 49-configuration conditioning sweep and physical benchmarks, generating CSV logs in `experiments/logs/` and plots in `experiments/figures/`.

### Run Interactive Web Platform & API
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Open [http://localhost:8000](http://localhost:8000) in your browser to access the interactive dashboard and [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger API documentation.

### Run via Docker
```bash
docker-compose up --build
```

---

## 4. Key Experimental Results

| Target $\kappa(J)$ | Algorithm | Success | Final Residual $\|r\|_2$ | Final $\|\nabla f\|_2$ | Status |
|---|---|---|---|---|---|
| $10^4$ | HQR-GNF (Proposed) | **TRUE** | $4.91 \times 10^{-4}$ | $5.65 \times 10^{-9}$ | Converged |
| $10^4$ | LM-NormalEquations | **TRUE** | $4.91 \times 10^{-4}$ | $2.13 \times 10^{-7}$ | Converged |
| $10^4$ | SteepestDescent-Armijo | FALSE | $6.65 \times 10^{-2}$ | $8.74 \times 10^{-3}$ | Stalled (Zig-Zag) |
| $10^8$ | HQR-GNF (Proposed) | **TRUE** | $4.57 \times 10^{-4}$ | $6.22 \times 10^{-8}$ | Converged |
| $10^8$ | LM-NormalEquations | **TRUE** | $4.57 \times 10^{-4}$ | $1.76 \times 10^{-8}$ | Near Critical Threshold |
| $10^{12}$ | HQR-GNF (Proposed) | **TRUE** | $4.68 \times 10^{-4}$ | $7.49 \times 10^{-8}$ | Converged |
| $10^{14}$ | HQR-GNF (Proposed) | **TRUE** | $1.03 \times 10^{-2}$ | $5.43 \times 10^{-7}$ | Converged |
| $10^{14}$ | SteepestDescent-Armijo | FALSE | $6.36 \times 10^{-2}$ | $9.41 \times 10^{-3}$ | Stalled |

---

## 5. Academic Citation & References

* **Trefethen, L. N., & Bau, D.** (1997). *Numerical Linear Algebra*. SIAM.
* **Nocedal, J., & Wright, S. J.** (2006). *Numerical Optimization*. Springer.
* **Golub, G. H., & Van Loan, C. F.** (2013). *Matrix Computations*. Johns Hopkins University Press.
* **Katsikis, V. N., Mourtas, S. D., Stanimirović, P. S., & Zhang, Y.** (2022). *IEEE Transactions on Neural Networks and Learning Systems*, 33(8), 3415–3426.
