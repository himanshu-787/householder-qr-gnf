"""
Householder QR Factorization with Wilkinson Backward Stability & Blue's Scaling.

References:
- GIAN Course on Solving Linear Systems and Computing Generalized Inverses Using
  Recurrent Neural Networks (IIT Indore, June 2025), Slides 29-59, 69-79.
- Trefethen & Bau, Numerical Linear Algebra (SIAM, 1997), Lectures 10-11, 16.
- Golub & Van Loan, Matrix Computations (4th ed.), Section 5.1.
"""

from typing import Tuple, List
import numpy as np


def blues_norm(x: np.ndarray) -> Tuple[float, float]:
    """
    Compute Euclidean 2-norm of vector x using Blue's scaling procedure.
    
    Protects against numerical underflow and overflow in finite-precision floating
    point arithmetic as detailed in GIAN Course Slide 34.
    
    Parameters:
        x: 1D NumPy array.
        
    Returns:
        (norm, scale_factor): The computed 2-norm and the maximum magnitude scaling factor.
    """
    scale = np.max(np.abs(x))
    if scale == 0.0 or not np.isfinite(scale):
        return 0.0, 1.0
    
    scaled_x = x / scale
    norm = scale * np.sqrt(np.dot(scaled_x, scaled_x))
    return norm, scale


def householder_reflector(x: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """
    Construct an elementary Householder reflector vector u and scalar gamma such that
    H = I - gamma * u * u^T satisfies:
        H * x = [-sign(x_0) * ||x||_2, 0, ..., 0]^T
        
    Uses the sign convention from GIAN Slide 36 to prevent catastrophic cancellation.
    
    Parameters:
        x: 1D NumPy array of length m.
        
    Returns:
        u: Householder reflection vector (length m, with u[0] = 1 after normalization).
        gamma: Scalar multiplier gamma = 2 / (u^T u).
        rho: The first component of the transformed vector (-sign(x_0) * ||x||_2).
    """
    m = len(x)
    if m == 0:
        return np.zeros(0), 0.0, 0.0
    
    norm_x, _ = blues_norm(x)
    if norm_x == 0.0:
        u = np.zeros(m, dtype=np.float64)
        u[0] = 1.0
        return u, 0.0, 0.0
    
    # Sign selection to avoid catastrophic cancellation:
    # If x[0] >= 0, choose -norm_x; if x[0] < 0, choose +norm_x.
    sign = 1.0 if x[0] >= 0.0 else -1.0
    rho = -sign * norm_x
    
    u = x.copy().astype(np.float64)
    u[0] -= rho
    
    # Normalize u so that u[0] = 1 for compact storage
    u_norm_sq = np.dot(u, u)
    if u_norm_sq == 0.0:
        gamma = 0.0
    else:
        gamma = 2.0 / u_norm_sq
        
    return u, gamma, rho


def householder_qr(A: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], List[float]]:
    """
    Compute the QR factorization of tall matrix A in R^{m x n} (m >= n) using
    Householder reflectors.
    
    Complexity: ~ 2*n*m^2 - (2/3)*m^3 flops (for m >> n, ~ 2*n*m^2 flops, linear in m).
    Never forms the explicit m x m matrix Q.
    
    Parameters:
        A: 2D NumPy array of shape (m, n) with m >= n.
        
    Returns:
        R_hat: Upper triangular matrix of shape (n, n).
        reflectors: List of n Householder vectors u_j.
        gammas: List of n scalar multipliers gamma_j.
    """
    m, n = A.shape
    if m < n:
        raise ValueError(f"Matrix must be tall or square (m >= n), got shape ({m}, {n}).")
        
    R = A.copy().astype(np.float64)
    reflectors: List[np.ndarray] = []
    gammas: List[float] = []
    
    for j in range(n):
        # Extract sub-vector for current column j from diagonal down
        x = R[j:m, j]
        u, gamma, rho = householder_reflector(x)
        
        # Apply reflector H_j = I - gamma * u * u^T to trailing submatrix R[j:m, j:n]
        # H_j * B = B - gamma * u * (u^T * B) in 4*(m-j)*(n-j) flops (GIAN Slide 46)
        if gamma != 0.0:
            sub_B = R[j:m, j:n]
            # w^T = u^T * sub_B (shape: 1 x (n-j))
            w = np.dot(u, sub_B)
            # sub_B = sub_B - gamma * (u outer w)
            sub_B -= gamma * np.outer(u, w)
            R[j:m, j:n] = sub_B
            
        # Ensure exact subdiagonal zeroing to avoid small machine epsilon residual leakage
        R[j, j] = rho
        R[j + 1:m, j] = 0.0
        
        reflectors.append(u)
        gammas.append(gamma)
        
    R_hat = R[:n, :n]
    return R_hat, reflectors, gammas


def apply_q_transpose(reflectors: List[np.ndarray], gammas: List[float], b: np.ndarray) -> np.ndarray:
    """
    Apply Q^T to vector b in-place without forming Q:
        c = Q^T * b = H_n * ... * H_2 * H_1 * b
    
    Complexity: O(m * n) flops, strictly linear in data dimension m.
    (GIAN Slides 43-50, 77).
    
    Parameters:
        reflectors: List of Householder vectors u_j from householder_qr.
        gammas: List of scalar multipliers gamma_j.
        b: Vector of shape (m,).
        
    Returns:
        c: Transformed vector of shape (m,). The first n elements correspond to c_hat.
    """
    c = b.copy().astype(np.float64)
    m = len(c)
    n = len(reflectors)
    
    for j in range(n):
        u = reflectors[j]
        gamma = gammas[j]
        if gamma != 0.0:
            # Sub-vector c[j:m]
            sub_c = c[j:m]
            dot_val = np.dot(u, sub_c)
            c[j:m] -= (gamma * dot_val) * u
            
    return c


def apply_q(reflectors: List[np.ndarray], gammas: List[float], y: np.ndarray) -> np.ndarray:
    """
    Apply Q to vector y in-place without forming Q:
        z = Q * y = H_1 * H_2 * ... * H_n * y
        
    Parameters:
        reflectors: List of Householder vectors u_j from householder_qr.
        gammas: List of scalar multipliers gamma_j.
        y: Vector of shape (m,).
        
    Returns:
        z: Transformed vector of shape (m,).
    """
    z = y.copy().astype(np.float64)
    m = len(z)
    n = len(reflectors)
    
    # Reverse order for Q = H_1 * H_2 * ... * H_n
    for j in reversed(range(n)):
        u = reflectors[j]
        gamma = gammas[j]
        if gamma != 0.0:
            sub_z = z[j:m]
            dot_val = np.dot(u, sub_z)
            z[j:m] -= (gamma * dot_val) * u
            
    return z


def back_substitution(R_hat: np.ndarray, c_hat: np.ndarray) -> np.ndarray:
    """
    Solve upper-triangular linear system R_hat * p = c_hat via back-substitution.
    
    Complexity: Exactly n^2 flops.
    
    Parameters:
        R_hat: Upper triangular matrix of shape (n, n).
        c_hat: Vector of shape (n,).
        
    Returns:
        p: Solution vector of shape (n,).
    """
    n = len(c_hat)
    p = np.zeros(n, dtype=np.float64)
    
    for i in reversed(range(n)):
        diag = R_hat[i, i]
        if np.abs(diag) < 1e-15:
            # Regularize near-singular pivots with tiny threshold
            diag = 1e-15 if diag >= 0 else -1e-15
        
        sum_val = np.dot(R_hat[i, i + 1:n], p[i + 1:n]) if i < n - 1 else 0.0
        p[i] = (c_hat[i] - sum_val) / diag
        
    return p


def estimate_condition_number(R_hat: np.ndarray) -> float:
    """
    Estimate or compute the exact condition number kappa(R_hat) = sigma_max / sigma_min.
    
    Since R_hat is derived from Householder QR, kappa(R_hat) equals kappa(A),
    completely avoiding the condition squaring kappa(A^T A) = kappa(A)^2.
    """
    try:
        s = np.linalg.svd(R_hat, compute_uv=False)
        s_max = s[0]
        s_min = s[-1]
        if s_min == 0.0:
            return float("inf")
        return float(s_max / s_min)
    except Exception:
        return float("inf")
