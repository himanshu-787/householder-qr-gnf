# Faculty Presentation & Viva Voce Preparation Guide

## Project Defense Core Message
"This project investigates the numerical vulnerability of classical Gauss-Newton normal equations in non-linear least squares, where condition numbers are squared ($\kappa(J^T J) = \kappa(J)^2$). By synthesizing concepts from our university coursework in Non-Convex Optimization and the advanced IIT Indore GIAN course on Recurrent Neural Networks and Generalized Inverses, we formulated a backward-stable Householder-QR Gauss-Newton Flow that preserves the condition number ($\kappa(\hat{R}) = \kappa(J)$), eliminates memory-bandwidth bottlenecks via a matrix-free $4nm$ flop projection, and guarantees continuous-time Lyapunov asymptotic stability."

---

## 1. Top 10 Faculty Viva Questions & Defensible Answers

### Q1: Why do Normal Equations square the condition number, and why does Householder QR prevent it?
**Answer**:
When forming $A^T A$, the singular values of $A^T A$ are $\sigma_i(A^T A) = \sigma_i(A)^2$. The condition number is defined as $\sigma_{\max} / \sigma_{\min}$, so $\kappa(A^T A) = (\kappa(A))^2$. 
In contrast, Householder QR decomposes $A = Q_1 \hat{R}$ where $Q_1$ has orthonormal columns ($Q_1^T Q_1 = I$). Since orthogonal transformations are isometric (preserving 2-norms: $\|Q_1 v\|_2 = \|v\|_2$), the singular values of $\hat{R}$ are identical to the singular values of $A$. Hence, $\kappa(\hat{R}) = \kappa(A)$.

### Q2: What is the computational complexity of your method compared to Levenberg-Marquardt?
**Answer**:
For tall Jacobian systems ($m \ge n$):
* Classical Levenberg-Marquardt forms $J^T J$ in $\sim m n^2$ flops, and performs Cholesky factorization in $\frac{1}{3} n^3$ flops. Total cost: $m n^2 + \frac{1}{3} n^3$ flops.
* Our Householder QR method computes $\hat{R}$ in $\sim 2 m n^2 - \frac{2}{3} n^3$ flops and projects the residual $c = Q^T r$ in $4mn$ flops using matrix-free dyadic reflector applications without forming $Q$. Back-substitution takes $n^2$ flops.
While Householder QR has an arithmetic constant approximately $2\times$ that of normal equations, it achieves full double-precision accuracy up to $\kappa(J) = 10^{15}$, whereas normal equations lose precision completely when $\kappa(J) \ge 10^8$.

### Q3: Why is steepest descent with exact or inexact line search ineffective in ill-conditioned non-convex valleys?
**Answer**:
As proved in our classroom lecture notes (Doc 1, pp. 4, 8), steepest descent enforces orthogonality between successive search directions: $\langle \nabla f(x_{k+1}), \nabla f(x_k) \rangle = 0$. In an ill-conditioned valley, the level curves are narrow eccentric ellipses. The steepest descent vector points almost transversely to the valley floor, causing severe zig-zagging. The Kantorovich inequality proves that the error contraction factor is bounded by $\sigma_k \ge \frac{4\kappa}{(\kappa+1)^2}$. As $\kappa \to \infty$, $\sigma_k \to 0$, causing asymptotic stalling.

### Q4: How does your continuous-time neural ODE flow connect to the GIAN course?
**Answer**:
The GIAN course at IIT Indore focused on continuous-time Recurrent Neural Networks (Gradient Neural Networks and Zeroing Neural Networks) for solving matrix equations. In our Continuous-ODE-Flow, we define the state dynamic $\dot{x}(t) = -\hat{R}(x(t))^{-1} Q_1(x(t))^T r(x(t))$. Under the energy Lyapunov candidate $\mathcal{V}(x) = \frac{1}{2}\|F(x) - y\|_2^2$, the time derivative along system trajectories is:
$$\frac{d\mathcal{V}}{dt} = \langle \nabla f(x), \dot{x} \rangle = -\|Q_1(x)^T r(x)\|_2^2 \le 0$$
guaranteeing unconditional Lyapunov stability and monotonic descent.

### Q5: What is Blue's scaling and why did you include it?
**Answer**:
As emphasized in GIAN Course Slide 34, computing $\|x\|_2 = \sqrt{\sum x_i^2}$ in finite-precision arithmetic risks catastrophic floating-point underflow (if $|x_i| < 10^{-19}$) or overflow (if $|x_i| > 10^{154}$). Blue's scaling computes $\beta = \max_i |x_i|$, scales $z = x / \beta$, and evaluates $\|x\|_2 = \beta \sqrt{\sum z_i^2}$, ensuring all intermediate squares lie safely in $[0, 1]$.

### Q6: How did you validate your implementation?
**Answer**:
We implemented a 21-test Pytest suite:
1. Elementary reflector verification: $H = I - \gamma u u^T$ is symmetric, orthogonal, and zeroes components below the pivot.
2. QR reconstruction error: $\|A - Q_1 \hat{R}\|_F / \|A\|_F \le 10 \epsilon_{\text{mach}}$.
3. Orthogonality verification: $\|Q_1^T Q_1 - I_n\|_2 \le 10 \epsilon_{\text{mach}}$.
4. Analytical Jacobian validation against complex-step and finite-difference Jacobians with relative error $< 10^{-4}$.
5. End-to-end convergence on strictly convex quadratics, Rosenbrock non-convex banana valley, and the 49-run conditioning sweep.

---

## 2. Live Demo Script for Faculty
1. **Show the Web UI**: Launch `uvicorn api.main:app --port 8000` and open `http://localhost:8000`.
2. **Execute Live Experiment**:
   * Select `synthetic` benchmark with condition number $\kappa = 10^8$.
   * Run `HQR-GNF (Proposed)`: Show convergence in $< 10$ iterations down to $10^{-4}$ residual norm.
   * Run `SteepestDescent-Armijo`: Show that it stalls with high residual norm ($> 0.05$) due to the zig-zag pathology.
3. **Show Sweep Tab**: Point out the 49-run benchmark plot where normal equations degrade at $\kappa = 10^8$, while HQR-GNF maintains stability up to $\kappa = 10^{14}$.
4. **Show 1D BVP Physical Inversion**: Display the reconstructed spatial diffusion profile $a(s)$ matching ground truth.
