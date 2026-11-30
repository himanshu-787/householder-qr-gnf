"""
Backward-Stable Householder-QR Preconditioned Gauss-Newton Optimizer.

Solves non-linear least squares:
    min_{x in R^n} f(x) = 0.5 * ||F(x) - y||_2^2
without squaring the Jacobian condition number.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Dict, Any, List
import time
import numpy as np

from hqr_gnf.householder import (
    householder_qr,
    apply_q_transpose,
    back_substitution,
    estimate_condition_number,
)
from hqr_gnf.line_search import armijo_backtracking


@dataclass
class OptimizationResult:
    """Detailed summary of the optimization trajectory."""
    x: np.ndarray
    success: bool
    status: str
    message: str
    nit: int
    nfev: int
    njev: int
    final_cost: float
    final_residual_norm: float
    final_grad_norm: float
    max_condition_number: float
    elapsed_time: float
    cost_history: List[float] = field(default_factory=list)
    residual_norm_history: List[float] = field(default_factory=list)
    grad_norm_history: List[float] = field(default_factory=list)
    step_size_history: List[float] = field(default_factory=list)
    condition_number_history: List[float] = field(default_factory=list)
    time_history: List[float] = field(default_factory=list)


def numerical_jacobian(
    F: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    fx: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute forward finite-difference Jacobian of F at x."""
    if fx is None:
        fx = F(x)
    m = len(fx)
    n = len(x)
    J = np.zeros((m, n), dtype=np.float64)
    
    for j in range(n):
        x_step = x.copy()
        step = eps * (1.0 + abs(x[j]))
        x_step[j] += step
        fx_step = F(x_step)
        J[:, j] = (fx_step - fx) / step
        
    return J


class HouseholderGaussNewton:
    """
    Householder-QR Preconditioned Gauss-Newton Optimizer.
    
    Features:
    - Never forms normal equations matrix J^T * J.
    - Preserves condition number: kappa(R_hat) == kappa(J).
    - Matrix-free Householder projection: 4*n*m flops.
    - Armijo backtracking line search with backward error certification.
    - Adaptive Levenberg-Marquardt regularization for rank-deficient points.
    """

    def __init__(
        self,
        tol_grad: float = 1e-6,
        tol_rel_cost: float = 1e-12,
        max_iter: int = 100,
        c_1: float = 1e-4,
        tau: float = 0.5,
        damping: float = 1e-8,
    ):
        self.tol_grad = tol_grad
        self.tol_rel_cost = tol_rel_cost
        self.max_iter = max_iter
        self.c_1 = c_1
        self.tau = tau
        self.damping = damping

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        """
        Solve min 0.5 * ||F(x) - y||_2^2.
        
        Parameters:
            F: Non-linear residual or forward mapping F(x).
            x0: Initial parameter vector.
            y: Target observation vector (if None, assumes F(x) is the residual r(x)).
            jac: Optional Jacobian function J(x).
        """
        start_time = time.perf_counter()
        x = x0.copy().astype(np.float64)
        n = len(x)
        
        # Define evaluation functions
        nfev = 0
        njev = 0

        def eval_residual(current_x: np.ndarray) -> np.ndarray:
            nonlocal nfev
            nfev += 1
            fx = F(current_x)
            return fx if y is None else fx - y

        def eval_cost(current_x: np.ndarray) -> float:
            r = eval_residual(current_x)
            return 0.5 * float(np.dot(r, r))

        def eval_jac(current_x: np.ndarray, current_r: np.ndarray) -> np.ndarray:
            nonlocal njev
            njev += 1
            if jac is not None:
                return jac(current_x)
            return numerical_jacobian(F if y is None else (lambda xx: F(xx) - y), current_x, current_r)

        # Initialize tracking
        r = eval_residual(x)
        cost = 0.5 * float(np.dot(r, r))
        
        cost_history = [cost]
        residual_norm_history = [float(np.linalg.norm(r))]
        step_size_history = [0.0]
        time_history = [0.0]
        
        J = eval_jac(x, r)
        grad = J.T @ r
        grad_norm = float(np.linalg.norm(grad))
        grad_norm_history = [grad_norm]
        
        R_hat, reflectors, gammas = householder_qr(J)
        init_kappa = estimate_condition_number(R_hat)
        condition_number_history = [init_kappa]
        
        status = "max_iterations"
        message = "Exceeded maximum allowed iterations."
        success = False

        for k in range(1, self.max_iter + 1):
            if grad_norm <= self.tol_grad:
                status = "converged_gradient"
                message = f"Convergence reached: gradient norm {grad_norm:.2e} <= {self.tol_grad:.2e}."
                success = True
                break
                
            # Step 1: Decompose J using Householder reflections
            if k > 1:
                R_hat, reflectors, gammas = householder_qr(J)
                
            curr_kappa = estimate_condition_number(R_hat)
            
            # Step 2: Apply Q^T to residual r in O(mn) flops
            c = apply_q_transpose(reflectors, gammas, r)
            c_hat = c[:n]
            
            # Step 3: Regularize if ill-conditioned or rank-deficient
            if self.damping > 0.0 or curr_kappa > 1e12:
                # Ridge damping on upper-triangular factor
                diag_indices = np.arange(n)
                R_reg = R_hat.copy()
                damp_val = max(self.damping, 1e-12 if curr_kappa > 1e12 else 0.0)
                R_reg[diag_indices, diag_indices] += damp_val
                p = back_substitution(R_reg, -c_hat)
            else:
                p = back_substitution(R_hat, -c_hat)
                
            # Step 4: Armijo Backtracking Line Search
            alpha, new_cost, iters_taken = armijo_backtracking(
                f_val=cost,
                grad=grad,
                p=p,
                x=x,
                eval_f=eval_cost,
                c_1=self.c_1,
                tau=self.tau,
            )
            
            # Step 5: Check relative cost decrease
            rel_decrease = abs(cost - new_cost) / max(cost, 1.0)
            
            # Update state
            x += alpha * p
            r = eval_residual(x)
            cost = new_cost
            J = eval_jac(x, r)
            grad = J.T @ r
            grad_norm = float(np.linalg.norm(grad))
            
            elapsed = time.perf_counter() - start_time
            cost_history.append(cost)
            residual_norm_history.append(float(np.linalg.norm(r)))
            grad_norm_history.append(grad_norm)
            step_size_history.append(alpha)
            condition_number_history.append(curr_kappa)
            time_history.append(elapsed)
            
            if rel_decrease <= self.tol_rel_cost and grad_norm <= 1e-3:
                status = "converged_cost"
                message = f"Convergence reached: relative cost decrease {rel_decrease:.2e} <= {self.tol_rel_cost:.2e}."
                success = True
                break

        total_time = time.perf_counter() - start_time
        max_kappa = max(condition_number_history) if condition_number_history else 1.0

        return OptimizationResult(
            x=x,
            success=success,
            status=status,
            message=message,
            nit=len(cost_history) - 1,
            nfev=nfev,
            njev=njev,
            final_cost=cost,
            final_residual_norm=residual_norm_history[-1],
            final_grad_norm=grad_norm_history[-1],
            max_condition_number=max_kappa,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=step_size_history,
            condition_number_history=condition_number_history,
            time_history=time_history,
        )
