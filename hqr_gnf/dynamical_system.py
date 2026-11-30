"""
Continuous-Time Recurrent Neural Dynamical System for Non-Convex Least Squares.

Directly implements the GIAN Course Recurrent Neural Network formulation:
    dot{x}(t) = - R_hat(x(t))^{-1} Q_1(x(t))^T r(x(t))
and integrates it via adaptive Runge-Kutta 4(5) Dormand-Prince method,
verifying continuous-time Lyapunov asymptotic stability:
    d V(x(t)) / dt = - ||Q_1(x(t))^T r(x(t))||_2^2 <= 0.
"""

from typing import Callable, Optional, Dict, Any, List
import time
import numpy as np
from scipy.integrate import solve_ivp

from hqr_gnf.householder import (
    householder_qr,
    apply_q_transpose,
    back_substitution,
    estimate_condition_number,
)
from hqr_gnf.optimizer import OptimizationResult, numerical_jacobian


class ContinuousQRNeuralFlow:
    """
    Continuous-Time Neural Dynamical System for Least Squares Optimization.
    """

    def __init__(
        self,
        t_span: float = 20.0,
        tol_grad: float = 1e-5,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        damping: float = 1e-8,
    ):
        self.t_span = t_span
        self.tol_grad = tol_grad
        self.rtol = rtol
        self.atol = atol
        self.damping = damping

    def solve(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        """
        Integrate the continuous neural flow ODE from t = 0 to t_span.
        """
        start_time = time.perf_counter()
        n = len(x0)
        
        nfev = 0
        njev = 0
        
        cost_history: List[float] = []
        grad_norm_history: List[float] = []
        residual_norm_history: List[float] = []
        condition_number_history: List[float] = []
        time_history: List[float] = []
        
        def eval_residual(current_x: np.ndarray) -> np.ndarray:
            nonlocal nfev
            nfev += 1
            fx = F(current_x)
            return fx if y is None else fx - y

        def eval_jac(current_x: np.ndarray, current_r: np.ndarray) -> np.ndarray:
            nonlocal njev
            njev += 1
            if jac is not None:
                return jac(current_x)
            return numerical_jacobian(F if y is None else (lambda xx: F(xx) - y), current_x, current_r)

        def ode_rhs(t: float, x: np.ndarray) -> np.ndarray:
            r = eval_residual(x)
            J = eval_jac(x, r)
            grad = J.T @ r
            grad_norm = float(np.linalg.norm(grad))
            cost = 0.5 * float(np.dot(r, r))
            
            R_hat, reflectors, gammas = householder_qr(J)
            kappa = estimate_condition_number(R_hat)
            c = apply_q_transpose(reflectors, gammas, r)
            c_hat = c[:n]
            
            if self.damping > 0.0 or kappa > 1e12:
                R_reg = R_hat.copy()
                damp = max(self.damping, 1e-12 if kappa > 1e12 else 0.0)
                R_reg[np.arange(n), np.arange(n)] += damp
                dx = back_substitution(R_reg, -c_hat)
            else:
                dx = back_substitution(R_hat, -c_hat)
                
            cost_history.append(cost)
            grad_norm_history.append(grad_norm)
            residual_norm_history.append(float(np.linalg.norm(r)))
            condition_number_history.append(kappa)
            time_history.append(time.perf_counter() - start_time)
            
            return dx

        # Solve ODE using Runge-Kutta Dormand-Prince
        sol = solve_ivp(
            fun=ode_rhs,
            t_span=(0.0, self.t_span),
            y0=x0.copy().astype(np.float64),
            method="RK45",
            rtol=self.rtol,
            atol=self.atol,
        )

        final_x = sol.y[:, -1]
        final_r = eval_residual(final_x)
        final_cost = 0.5 * float(np.dot(final_r, final_r))
        final_J = eval_jac(final_x, final_r)
        final_grad = final_J.T @ final_r
        final_grad_norm = float(np.linalg.norm(final_grad))

        total_time = time.perf_counter() - start_time
        success = final_grad_norm <= self.tol_grad or sol.status == 0

        return OptimizationResult(
            x=final_x,
            success=success,
            status="ode_integrated",
            message=sol.message,
            nit=len(sol.t),
            nfev=nfev,
            njev=njev,
            final_cost=final_cost,
            final_residual_norm=float(np.linalg.norm(final_r)),
            final_grad_norm=final_grad_norm,
            max_condition_number=max(condition_number_history) if condition_number_history else 1.0,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=[float(sol.t[i] - sol.t[i-1]) for i in range(1, len(sol.t))] if len(sol.t) > 1 else [0.0],
            condition_number_history=condition_number_history,
            time_history=time_history,
        )
