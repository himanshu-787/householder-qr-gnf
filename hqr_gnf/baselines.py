"""
Baseline Optimization Algorithms for Non-Convex Least Squares Benchmarking.

Includes:
1. LevenbergMarquardtNormalEquations (Classical Cholesky / Normal Equations, squares kappa)
2. SteepestDescentArmijo (Doc 1, pp. 4, 15)
3. PolyakHeavyBall (Doc 1, p. 8)
4. AdamOptimizer (Doc 1, p. 8)
5. SciPyLMWrapper (Scipy baseline)
"""

from typing import Callable, Optional, List
import time
import numpy as np
from scipy.optimize import least_squares

from hqr_gnf.optimizer import OptimizationResult, numerical_jacobian
from hqr_gnf.line_search import armijo_backtracking


class LevenbergMarquardtNormalEquations:
    """
    Classical Levenberg-Marquardt using explicit Normal Equations:
        (J^T * J + lambda * I) p = -J^T * r
    Explicitly subject to condition number squaring: kappa(J^T * J) = kappa(J)^2.
    """

    def __init__(
        self,
        tol_grad: float = 1e-6,
        max_iter: int = 100,
        initial_lambda: float = 1e-3,
    ):
        self.tol_grad = tol_grad
        self.max_iter = max_iter
        self.initial_lambda = initial_lambda

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        start_time = time.perf_counter()
        x = x0.copy().astype(np.float64)
        n = len(x)
        lam = self.initial_lambda

        nfev = 0
        njev = 0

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

        # Explicitly square condition number by forming normal equations
        JTJ = J.T @ J
        try:
            s = np.linalg.svd(JTJ, compute_uv=False)
            curr_kappa = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
        except Exception:
            curr_kappa = float("inf")
        condition_number_history = [curr_kappa]

        status = "max_iterations"
        message = "Exceeded max iterations."
        success = False

        for k in range(1, self.max_iter + 1):
            if grad_norm <= self.tol_grad:
                status = "converged_gradient"
                message = f"Converged: grad norm {grad_norm:.2e} <= {self.tol_grad:.2e}."
                success = True
                break

            # Normal equations solve: (J^T J + lambda I) p = -grad
            JTJ = J.T @ J
            try:
                s = np.linalg.svd(JTJ, compute_uv=False)
                curr_kappa = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
            except Exception:
                curr_kappa = float("inf")

            A = JTJ + lam * np.eye(n)
            try:
                p = np.linalg.solve(A, -grad)
            except np.linalg.LinAlgError:
                # Normal equations matrix became numerically singular due to condition squaring
                status = "singular_matrix_failure"
                message = f"Normal equations matrix became numerically singular at iteration {k} (condition: {curr_kappa:.2e})."
                break

            x_trial = x + p
            r_trial = eval_residual(x_trial)
            cost_trial = 0.5 * float(np.dot(r_trial, r_trial))

            if cost_trial < cost:
                # Accept step and decrease lambda
                x = x_trial
                r = r_trial
                cost = cost_trial
                lam = max(lam / 10.0, 1e-12)
                J = eval_jac(x, r)
                grad = J.T @ r
                grad_norm = float(np.linalg.norm(grad))
            else:
                # Reject step and increase lambda
                lam = min(lam * 10.0, 1e12)

            elapsed = time.perf_counter() - start_time
            cost_history.append(cost)
            residual_norm_history.append(float(np.linalg.norm(r)))
            grad_norm_history.append(grad_norm)
            step_size_history.append(float(np.linalg.norm(p)))
            condition_number_history.append(curr_kappa)
            time_history.append(elapsed)

        total_time = time.perf_counter() - start_time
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
            max_condition_number=max(condition_number_history) if condition_number_history else 1.0,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=step_size_history,
            condition_number_history=condition_number_history,
            time_history=time_history,
        )


class SteepestDescentArmijo:
    """
    Standard Steepest Descent with Armijo Backtracking Line Search.
    (Document 1, Pages 4, 15).
    """

    def __init__(
        self,
        tol_grad: float = 1e-6,
        max_iter: int = 100,
        c_1: float = 1e-4,
        tau: float = 0.5,
    ):
        self.tol_grad = tol_grad
        self.max_iter = max_iter
        self.c_1 = c_1
        self.tau = tau

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        start_time = time.perf_counter()
        x = x0.copy().astype(np.float64)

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
        condition_number_history = [1.0]

        status = "max_iterations"
        message = "Exceeded max iterations."
        success = False

        for k in range(1, self.max_iter + 1):
            if grad_norm <= self.tol_grad:
                status = "converged_gradient"
                message = f"Converged: grad norm {grad_norm:.2e} <= {self.tol_grad:.2e}."
                success = True
                break

            p = -grad  # Steepest descent direction
            alpha, new_cost, iters = armijo_backtracking(
                f_val=cost,
                grad=grad,
                p=p,
                x=x,
                eval_f=eval_cost,
                c_1=self.c_1,
                tau=self.tau,
            )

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
            condition_number_history.append(1.0)
            time_history.append(elapsed)

        total_time = time.perf_counter() - start_time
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
            max_condition_number=1.0,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=step_size_history,
            condition_number_history=condition_number_history,
            time_history=time_history,
        )


class PolyakHeavyBall:
    """
    Gradient Descent with Polyak Heavy-Ball Momentum.
    (Document 1, Page 8).
    x_{k+1} = x_k - alpha * grad(f(x_k)) + beta * (x_k - x_{k-1})
    """

    def __init__(
        self,
        lr: float = 1e-3,
        beta: float = 0.9,
        tol_grad: float = 1e-6,
        max_iter: int = 100,
    ):
        self.lr = lr
        self.beta = beta
        self.tol_grad = tol_grad
        self.max_iter = max_iter

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        start_time = time.perf_counter()
        x = x0.copy().astype(np.float64)
        x_prev = x.copy()

        nfev = 0
        njev = 0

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

        status = "max_iterations"
        message = "Exceeded max iterations."
        success = False

        for k in range(1, self.max_iter + 1):
            if grad_norm <= self.tol_grad:
                status = "converged_gradient"
                message = f"Converged: grad norm {grad_norm:.2e} <= {self.tol_grad:.2e}."
                success = True
                break

            momentum_step = self.beta * (x - x_prev)
            gradient_step = -self.lr * grad
            dx = gradient_step + momentum_step

            x_prev = x.copy()
            x += dx

            r = eval_residual(x)
            cost = 0.5 * float(np.dot(r, r))
            J = eval_jac(x, r)
            grad = J.T @ r
            grad_norm = float(np.linalg.norm(grad))

            elapsed = time.perf_counter() - start_time
            cost_history.append(cost)
            residual_norm_history.append(float(np.linalg.norm(r)))
            grad_norm_history.append(grad_norm)
            step_size_history.append(float(np.linalg.norm(dx)))
            time_history.append(elapsed)

        total_time = time.perf_counter() - start_time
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
            max_condition_number=1.0,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=step_size_history,
            condition_number_history=[1.0] * len(cost_history),
            time_history=time_history,
        )


class AdamOptimizer:
    """
    Adaptive Moment Estimation (ADAM).
    (Document 1, Page 8).
    """

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        tol_grad: float = 1e-6,
        max_iter: int = 100,
    ):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.tol_grad = tol_grad
        self.max_iter = max_iter

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        start_time = time.perf_counter()
        x = x0.copy().astype(np.float64)
        m_vec = np.zeros_like(x)
        v_vec = np.zeros_like(x)

        nfev = 0
        njev = 0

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

        status = "max_iterations"
        message = "Exceeded max iterations."
        success = False

        for k in range(1, self.max_iter + 1):
            if grad_norm <= self.tol_grad:
                status = "converged_gradient"
                message = f"Converged: grad norm {grad_norm:.2e} <= {self.tol_grad:.2e}."
                success = True
                break

            m_vec = self.beta1 * m_vec + (1.0 - self.beta1) * grad
            v_vec = self.beta2 * v_vec + (1.0 - self.beta2) * (grad ** 2)

            m_hat = m_vec / (1.0 - self.beta1 ** k)
            v_hat = v_vec / (1.0 - self.beta2 ** k)

            dx = -self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            x += dx

            r = eval_residual(x)
            cost = 0.5 * float(np.dot(r, r))
            J = eval_jac(x, r)
            grad = J.T @ r
            grad_norm = float(np.linalg.norm(grad))

            elapsed = time.perf_counter() - start_time
            cost_history.append(cost)
            residual_norm_history.append(float(np.linalg.norm(r)))
            grad_norm_history.append(grad_norm)
            step_size_history.append(float(np.linalg.norm(dx)))
            time_history.append(elapsed)

        total_time = time.perf_counter() - start_time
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
            max_condition_number=1.0,
            elapsed_time=total_time,
            cost_history=cost_history,
            residual_norm_history=residual_norm_history,
            grad_norm_history=grad_norm_history,
            step_size_history=step_size_history,
            condition_number_history=[1.0] * len(cost_history),
            time_history=time_history,
        )


class SciPyLMWrapper:
    """Wrapper around scipy.optimize.least_squares (method='lm')."""

    def __init__(self, tol: float = 1e-6, max_iter: int = 100):
        self.tol = tol
        self.max_iter = max_iter

    def minimize(
        self,
        F: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        y: Optional[np.ndarray] = None,
        jac: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> OptimizationResult:
        start_time = time.perf_counter()
        
        def fun(xx: np.ndarray) -> np.ndarray:
            fx = F(xx)
            return fx if y is None else fx - y

        res = least_squares(
            fun=fun,
            x0=x0,
            jac=jac if jac is not None else "2-point",
            method="lm",
            ftol=self.tol,
            gtol=self.tol,
            max_nfev=self.max_iter * len(x0) * 2,
        )
        total_time = time.perf_counter() - start_time

        cost = 0.5 * float(np.dot(res.fun, res.fun))
        grad = res.grad
        grad_norm = float(np.linalg.norm(grad))

        return OptimizationResult(
            x=res.x,
            success=res.success,
            status=str(res.status),
            message=res.message,
            nit=res.nfev,
            nfev=res.nfev,
            njev=res.njev if res.njev is not None else 0,
            final_cost=cost,
            final_residual_norm=float(np.linalg.norm(res.fun)),
            final_grad_norm=grad_norm,
            max_condition_number=1.0,
            elapsed_time=total_time,
            cost_history=[cost],
            residual_norm_history=[float(np.linalg.norm(res.fun))],
            grad_norm_history=[grad_norm],
            step_size_history=[0.0],
            condition_number_history=[1.0],
            time_history=[total_time],
        )
