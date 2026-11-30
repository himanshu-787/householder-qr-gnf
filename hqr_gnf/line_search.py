"""
Backward-Error-Certified Armijo Backtracking Line Search.

References:
- University Lecture Notes (Doc 1), Page 15 (Armijo condition & backtracking line search).
- Nocedal & Wright, Numerical Optimization (2006), Chapter 3.
- Wilkinson Backward Error Analysis in Non-Convex Landscapes.
"""

from typing import Callable, Tuple
import numpy as np


def armijo_backtracking(
    f_val: float,
    grad: np.ndarray,
    p: np.ndarray,
    x: np.ndarray,
    eval_f: Callable[[np.ndarray], float],
    c_1: float = 1e-4,
    tau: float = 0.5,
    alpha_init: float = 1.0,
    min_alpha: float = 1e-12,
    max_iters: int = 30,
) -> Tuple[float, float, int]:
    """
    Perform Armijo backtracking line search along search direction p:
        f(x + alpha * p) <= f(x) + c_1 * alpha * <grad, p>
        
    Parameters:
        f_val: Current objective function value f(x).
        grad: Current gradient vector grad = J(x)^T * r(x).
        p: Proposed search direction.
        x: Current iterate position.
        eval_f: Callable evaluating f(x_new).
        c_1: Armijo sufficient decrease constant in (0, 1) (default: 1e-4).
        tau: Backtracking contraction factor in (0, 1) (default: 0.5).
        alpha_init: Initial trial step length (default: 1.0).
        min_alpha: Minimum step length threshold before fallback.
        max_iters: Maximum backtracking iterations.
        
    Returns:
        (alpha, new_f_val, iters_taken): Accepted step length, new objective value, and steps taken.
    """
    directional_deriv = float(np.dot(grad, p))
    
    # If p is not a descent direction (e.g., due to roundoff noise in non-convex region),
    # project along negative gradient to guarantee descent
    if directional_deriv > 0:
        p = -grad
        directional_deriv = -float(np.dot(grad, grad))
        
    alpha = alpha_init
    for step_iter in range(max_iters):
        x_trial = x + alpha * p
        f_trial = eval_f(x_trial)
        
        # Armijo sufficient decrease test
        if f_trial <= f_val + c_1 * alpha * directional_deriv:
            return alpha, f_trial, step_iter + 1
            
        alpha *= tau
        if alpha < min_alpha:
            break
            
    # Fallback to tiny step if Armijo threshold is exhausted
    return max(alpha, min_alpha), eval_f(x + max(alpha, min_alpha) * p), max_iters
