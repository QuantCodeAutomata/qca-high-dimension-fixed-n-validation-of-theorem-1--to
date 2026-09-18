"""
PCA utility functions for the high-dimension fixed-n validation experiments.

Key design principle: avoid forming p x p covariance matrices.
Instead use the n x n dual covariance W = Y^T Y / (n p) for sample PCA,
and the k x k Gram A^T A for population PCA.

# Custom — Context7 found no library equivalent (paper Theorem 1 / Appendix B methodology)
"""

from __future__ import annotations
import numpy as np
from src.constants import K


def compute_population_basis(
    B_p: np.ndarray,
    Sigma_f: np.ndarray,
) -> np.ndarray:
    """
    Compute orthonormal population eigenvectors of Sigma_0 = B_p Sigma_f B_p^T
    using rank-k Gram duality to avoid p x p eigendecomposition.

    Algorithm:
        A = B_p @ Sigma_f^(1/2)          [p x k]
        A^T A eigendecomp -> (xi, U)      [k x k]
        b_j = A u_j / ||A u_j||

    Eigenvectors are returned in descending order of eigenvalue of Sigma_0.

    Parameters
    ----------
    B_p : np.ndarray, shape (p, k)
        Loading matrix prefix.
    Sigma_f : np.ndarray, shape (k, k)
        Factor covariance (assumed diagonal positive definite).

    Returns
    -------
    b : np.ndarray, shape (p, k)
        Orthonormal population factor directions; b[:, j] is the j-th
        population eigenvector.
    """
    k = Sigma_f.shape[0]
    # Sigma_f is diagonal: sqrt entry-wise
    Sigma_f_sqrt = np.diag(np.sqrt(np.diag(Sigma_f)))  # k x k diagonal

    A = B_p @ Sigma_f_sqrt  # p x k

    # k x k symmetric eigendecomposition
    ATA = A.T @ A
    xi, U = np.linalg.eigh(ATA)  # ascending order

    # Sort descending
    idx = np.argsort(xi)[::-1]
    xi = xi[idx]
    U = U[:, idx]  # k x k

    # Recover population eigenvectors: b_j = A u_j / ||A u_j||
    b = np.empty((A.shape[0], k), dtype=np.float64)
    for j in range(k):
        v = A @ U[:, j]  # p-vector
        norm_v = np.linalg.norm(v)
        assert norm_v > 1e-12, f"Population eigenvector {j} has near-zero norm"
        b[:, j] = v / norm_v

    return b


def compute_dual_eigensystem(
    Y_pn: np.ndarray,
    n: int,
    p: int,
    k: int = K,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the scaled dual sample covariance and its top-k eigensystem,
    then reconstruct asset-space sample eigenvectors via Gram duality.

    W = Y_pn^T Y_pn / (n * p)    [n x n]
    Eigendecompose W -> ordered theta_1 >= ... >= theta_n
    h_j = Y_pn w_j / (sqrt(n*p) * sqrt(theta_j))

    Parameters
    ----------
    Y_pn : np.ndarray, shape (p, n)
        Observation matrix prefix.
    n : int
        Number of time periods.
    p : int
        Cross-sectional dimension.
    k : int
        Number of factors to extract.

    Returns
    -------
    theta : np.ndarray, shape (k,)
        Top k eigenvalues of W in descending order.
    w : np.ndarray, shape (n, k)
        Corresponding dual eigenvectors.
    h : np.ndarray, shape (p, k)
        Reconstructed asset-space sample eigenvectors.
    all_eigvals : np.ndarray, shape (n,)
        All eigenvalues of W in descending order (needed for bulk estimation).
    """
    scale = float(n * p)
    W = (Y_pn.T @ Y_pn) / scale  # n x n

    # Full eigendecomposition of n x n symmetric matrix
    eigvals, eigvecs = np.linalg.eigh(W)  # ascending

    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    theta = eigvals[:k]
    w = eigvecs[:, :k]  # n x k

    # Reconstruct h_j = Y_pn w_j / (sqrt(n*p) * sqrt(theta_j))
    normalizer = np.sqrt(scale)
    h = np.empty((p, k), dtype=np.float64)
    for j in range(k):
        v = Y_pn @ w[:, j]  # p-vector: O(p * n)
        denom = normalizer * np.sqrt(np.abs(theta[j]))
        h[:, j] = v / denom

    return theta, w, h, eigvals


def compute_W_bulk_eigenvalue(all_eigvals: np.ndarray, k: int = K) -> float:
    """
    Compute the average bulk eigenvalue of W:
        l = (1 / (n - k)) * (trace(W) - sum_{j=1}^k theta_j)

    Used in Theorem 2 estimator: OE_hat_j = l / theta_j.

    Parameters
    ----------
    all_eigvals : np.ndarray, shape (n,)
        All eigenvalues of W in descending order.
    k : int
        Number of top (signal) eigenvalues to exclude.

    Returns
    -------
    float
        Average bulk eigenvalue l.
    """
    n = len(all_eigvals)
    bulk_sum = np.sum(all_eigvals[k:])  # sum of trailing (n-k) eigenvalues
    l = bulk_sum / (n - k)
    return float(l)
