"""
Asymptotic error quantities from Theorem 1 (paper's Section 8 diagonal calibration).

For the baseline diagonal calibration (G_B diagonal, Sigma_f diagonal):
  N = G_B^(1/2) (F_n F_n^T / n) G_B^(1/2)    [k x k matrix]
  nu_j = j-th eigenvector of N (descending eigenvalue order)
  lambda_j = j-th eigenvalue of N

  OE_j = delta^2 / (n lambda_j + delta^2)
  RE_j = 1 - (nu_j^T e_j)^2                   sin^2 angle(nu_j, e_j)
  IE_j = (n lambda_j / (n lambda_j + delta^2)) * RE_j
  TE_j = OE_j + IE_j

# Custom — Context7 found no library equivalent (paper Theorem 1 asymptotic formulas)
"""

from __future__ import annotations
import numpy as np
from src.constants import K, G_B, IDIO_VAR_DAILY


def compute_N_matrix(
    F_n: np.ndarray,
    G_B_mat: np.ndarray = G_B,
    n: int | None = None,
) -> np.ndarray:
    """
    Compute the k x k asymptotic rotation matrix N.

    N = G_B^(1/2) (F_n F_n^T / n) G_B^(1/2)

    Parameters
    ----------
    F_n : np.ndarray, shape (k, n)
        Realized factor matrix for this path.
    G_B_mat : np.ndarray, shape (k, k)
        Limiting loading Gram matrix (diagonal).
    n : int or None
        Sample size; inferred from F_n.shape[1] if None.

    Returns
    -------
    np.ndarray, shape (k, k)
        Symmetric positive semi-definite N matrix.
    """
    if n is None:
        n = F_n.shape[1]
    k = G_B_mat.shape[0]
    G_B_sqrt = np.diag(np.sqrt(np.diag(G_B_mat)))  # diagonal sqrt
    FFT_n = (F_n @ F_n.T) / n                       # k x k
    N = G_B_sqrt @ FFT_n @ G_B_sqrt                 # k x k
    return N


def compute_asymptotic_errors(
    F_n: np.ndarray,
    G_B_mat: np.ndarray = G_B,
    delta_sq: float = IDIO_VAR_DAILY,
    n: int | None = None,
    k: int = K,
) -> dict[str, np.ndarray]:
    """
    Compute pathwise asymptotic error components for all k factors.

    Parameters
    ----------
    F_n : np.ndarray, shape (k, n)
        Realized factor matrix (used as F_n columns 0:n).
    G_B_mat : np.ndarray, shape (k, k)
        Limiting loading Gram matrix.
    delta_sq : float
        Idiosyncratic daily variance (delta^2 in the paper).
    n : int or None
        Sample size; inferred from F_n.shape[1] if None.
    k : int
        Number of factors.

    Returns
    -------
    dict with keys:
        lambda_j : np.ndarray (k,) — eigenvalues of N (descending)
        RE       : np.ndarray (k,) — rotation errors
        OE       : np.ndarray (k,) — out-of-subspace errors
        IE       : np.ndarray (k,) — in-subspace contributions
        TE       : np.ndarray (k,) — total errors
        nu       : np.ndarray (k, k) — columns are eigenvectors of N
    """
    if n is None:
        n = F_n.shape[1]

    N = compute_N_matrix(F_n, G_B_mat, n)

    # Eigendecompose k x k symmetric N
    eigvals, eigvecs = np.linalg.eigh(N)  # ascending
    idx = np.argsort(eigvals)[::-1]       # descending
    lambda_j = eigvals[idx]
    nu = eigvecs[:, idx]  # columns are nu_j

    # Canonical basis vectors in R^k
    e = np.eye(k)

    # Rotation error: RE_j = 1 - (nu_j^T e_j)^2
    RE = 1.0 - np.array([float(nu[:, j] @ e[:, j]) ** 2 for j in range(k)])
    RE = np.clip(RE, 0.0, 1.0)

    # Out-of-subspace error: OE_j = delta^2 / (n lambda_j + delta^2)
    signal = n * lambda_j
    OE = delta_sq / (signal + delta_sq)
    OE = np.clip(OE, 0.0, 1.0)

    # In-subspace contribution: IE_j = (n lambda_j / (n lambda_j + delta^2)) * RE_j
    IE = (signal / (signal + delta_sq)) * RE
    IE = np.clip(IE, 0.0, 1.0)

    # Total asymptotic error
    TE = OE + IE

    return {
        "lambda_j": lambda_j,
        "RE": RE,
        "OE": OE,
        "IE": IE,
        "TE": TE,
        "nu": nu,
    }


def compute_W0_eigenvalues(
    F_n: np.ndarray,
    G_B_mat: np.ndarray = G_B,
    n: int | None = None,
) -> np.ndarray:
    """
    Compute the top-k non-zero eigenvalues of the n x n population dual covariance
    W_0 = F_n^T G_B F_n / n using the k x k Gram shortcut (same non-zero spectrum as N).

    Parameters
    ----------
    F_n : np.ndarray, shape (k, n)
    G_B_mat : np.ndarray, shape (k, k)
    n : int or None

    Returns
    -------
    np.ndarray, shape (k,)
        Top-k eigenvalues in descending order.
    """
    if n is None:
        n = F_n.shape[1]
    N = compute_N_matrix(F_n, G_B_mat, n)
    eigvals = np.linalg.eigvalsh(N)
    return np.sort(eigvals)[::-1]


def compute_oe_estimator(
    all_eigvals: np.ndarray,
    theta: np.ndarray,
    k: int = K,
) -> tuple[float, np.ndarray]:
    """
    Compute the Theorem 2 observable out-of-subspace error estimator.

    l = (1 / (n - k)) * (trace(W) - sum_{j=1}^k theta_j)   [bulk average]
    OE_hat_j = l / theta_j

    Parameters
    ----------
    all_eigvals : np.ndarray, shape (n,)
        All eigenvalues of W in descending order.
    theta : np.ndarray, shape (k,)
        Top-k eigenvalues (= all_eigvals[:k]).
    k : int
        Number of factors.

    Returns
    -------
    l : float
        Average bulk eigenvalue.
    OE_hat : np.ndarray, shape (k,)
        Observable estimator of OE per factor.
    """
    n = len(all_eigvals)
    bulk_sum = np.sum(all_eigvals[k:])
    l = bulk_sum / (n - k)
    OE_hat = l / theta
    return float(l), OE_hat
