# Mathematical Research Specification

## 1. Project Title
**Backward-Stable Householder-QR Preconditioned Gauss-Newton Dynamical Systems for Severely Ill-Conditioned Non-Linear Inverse Problems (HQR-GNF)**

---

## 2. Theoretical Motivation & Pedagogy
This project directly bridges the core theoretical gap identified in university coursework on **Non-Convex Optimization** and the advanced matrix factorization & recurrent dynamical neural frameworks taught in the **GIAN Course at IIT Indore** (*"Solving Linear Systems and Computing Generalized Inverses Using Recurrent Neural Networks"*).

### The Normal Equations Pathology
In standard non-convex non-linear least squares:
$$\min_{x \in \mathbb{R}^n} f(x) = \frac{1}{2} \|F(x) - y^\delta\|_2^2, \quad F: \mathbb{R}^n \to \mathbb{R}^m, \; m \ge n$$
the classical Gauss-Newton and Levenberg-Marquardt methods linearize the residual $r(x) = F(x) - y^\delta$ around iterate $x_k$ using the Jacobian $J(x_k) = \nabla F(x_k) \in \mathbb{R}^{m \times n}$:
$$\min_{p} \frac{1}{2} \|J(x_k) p + r(x_k)\|_2^2$$
The first-order necessary condition (FONC) yields the classical **Normal Equations**:
$$(J_k^T J_k) p_k = -J_k^T r_k$$
As proved in the university lecture notes, the system matrix $A_k = J_k^T J_k$ has condition number:
$$\kappa(J_k^T J_k) = (\kappa(J_k))^2$$
where $\kappa(J) = \sigma_{\max}(J) / \sigma_{\min}(J)$. 

When the underlying physical forward model is ill-conditioned (common in boundary value problems, geophysical inversion, impedance tomography, and deep neural representations), $\kappa(J_k) \ge 10^7$. 
Normal equations square this to:
$$\kappa(J_k^T J_k) \ge 10^{14}$$
In standard IEEE-754 double precision floating-point arithmetic ($\epsilon_{\text{mach}} \approx 1.11 \times 10^{-16}$), 14 out of the 16 available decimal digits of precision are lost to roundoff cancellation. In steepest descent and second-order steps, the Kantorovich contraction factor drops to zero:
$$\sigma_k \ge \frac{4\kappa(J_k^T J_k)}{(\kappa(J_k^T J_k) + 1)^2} \approx \frac{4}{\kappa(J_k)^2} \to 0$$
causing numerical stagnation, severe zig-zagging, and singular matrix errors.

---

## 3. Proposed Mathematical Innovation: Householder-QR Preconditioned Gauss-Newton Flow

Rather than forming the normal equations, we decompose the $m \times n$ Jacobian $J(x_k)$ via normwise backward-stable **Householder Reflections** as taught in GIAN Slides 29–50:
$$J(x_k) = Q_k \begin{bmatrix} \hat{R}_k \\ 0 \end{bmatrix} = Q_{k,1} \hat{R}_k$$
where $Q_k \in \mathbb{R}^{m \times m}$ is orthogonal ($Q_k^T Q_k = I_m$), $Q_{k,1} \in \mathbb{R}^{m \times n}$, and $\hat{R}_k \in \mathbb{R}^{n \times n}$ is upper triangular with non-zero diagonal entries.

### Property 1: Condition Number Invariance
Because orthogonal transformations preserve Euclidean 2-norms:
$$\sigma_i(\hat{R}_k) = \sigma_i(J(x_k)) \quad \forall i=1, \dots, n \implies \kappa(\hat{R}_k) = \kappa(J(x_k))$$
**The condition number is never squared.** For $\kappa(J_k) = 10^7$, $\kappa(\hat{R}_k) = 10^7$, leaving 9 full decimal digits of precision.

### Property 2: Matrix-Free Reflector Formulation ($4nm$ flops)
The orthogonal matrix $Q_k$ is represented as the product of $n$ elementary Householder reflectors:
$$Q_k = H_1 H_2 \cdots H_n, \quad H_j = I - \gamma_j u_j u_j^T, \quad \gamma_j = \frac{2}{u_j^T u_j}$$
We never form $Q_k$ or $Q_k^T$ explicitly as an $m \times m$ matrix. To project the residual vector $r_k \in \mathbb{R}^m$, we apply the dyadic update directly:
$$H_j v = v - \gamma_j u_j (u_j^T v)$$
which requires only $4m$ operations per reflector, yielding total projection cost $\mathcal{O}(nm)$ operations instead of $\mathcal{O}(m^2 n)$ or $\mathcal{O}(m^3)$.

### Property 3: Continuous-Time Neural Dynamical System (GIAN ZNN/GNN)
We formulate the optimizer as a continuous-time dissipative state-space dynamical system:
$$\dot{x}(t) = -\hat{R}(x(t))^{-1} Q_1(x(t))^T r(x(t))$$
Defining the energy Lyapunov function $\mathcal{V}(x) = \frac{1}{2} \|F(x) - y^\delta\|_2^2$, its time derivative along the trajectory is:
$$\frac{d\mathcal{V}}{dt} = \langle \nabla f(x), \dot{x} \rangle = \langle J(x)^T r(x), -\hat{R}(x)^{-1} Q_1(x)^T r(x) \rangle$$
Since $J(x) = Q_1(x) \hat{R}(x)$, we have $J(x)^T = \hat{R}(x)^T Q_1(x)^T$:
$$\frac{d\mathcal{V}}{dt} = - \langle \hat{R}(x)^T Q_1(x)^T r(x), \hat{R}(x)^{-1} Q_1(x)^T r(x) \rangle = - \|Q_1(x)^T r(x)\|_2^2 \le 0$$
Monotonic energy dissipation is guaranteed unconditionally without condition-squaring stiffness.

### Property 4: Wilkinson Backward Stability Certification
By Wilkinson's backward error theorem (GIAN Slide 57), finite-precision Householder factorization satisfies:
$$\widehat{Q}_k \widehat{R}_k = J_k + E_k, \quad \frac{\|E_k\|_2}{\|J_k\|_2} \le c \cdot n \cdot \epsilon_{\text{mach}}$$
The computed search direction $\hat{p}_k$ satisfies:
$$\frac{\|\hat{p}_k - p_k^*\|_2}{\|p_k^*\|_2} \le \kappa(J_k) \cdot \mathcal{O}(\epsilon_{\text{mach}})$$
in stark contrast to normal equations which yield error proportional to $(\kappa(J_k))^2 \cdot \mathcal{O}(\epsilon_{\text{mach}})$.

---

## 4. Testbed Benchmarks & Physical Inverse Problems
1. **Controllable Ill-Conditioned Non-Linear Benchmark**: Extended Chebyquad and ill-conditioned non-linear polynomial systems where singular values decay exponentially: $\sigma_i = \sigma_1 \cdot 10^{-\alpha (i-1)/(n-1)}$, allowing exact control of condition number $\kappa \in [10^2, 10^{15}]$.
2. **Non-Linear Elliptic Boundary Value Problem (1D BVP)**:
   $$-\frac{d}{ds}\left( a(s) \frac{du}{ds} \right) + u^3 = g(s), \quad s \in (0, 1), \; u(0) = u(1) = 0$$
   Estimating spatial parameter field $a(s)$ from boundary flux measurements.
3. **2D Electrical Impedance Tomography (EIT)**:
   $$\nabla \cdot (\sigma(x, y) \nabla u) = 0 \quad \text{in } \Omega \subset \mathbb{R}^2$$
   Reconstructing non-linear interior conductivity $\sigma(x, y)$ from 16 boundary voltage measurements.
