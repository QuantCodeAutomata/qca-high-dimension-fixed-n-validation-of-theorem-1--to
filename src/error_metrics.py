"""
Finite-sample error metrics for principal-direction estimation.

Decomposition identity (pathwise):
    TE_j = OE_j + IE_j

where:
    TE_j = 1 - (h_j^T b_j)^2                          total error
    OE_j = 1 - ||Pi h_j||^2 = 1 - ||b^T h_j||^2      out-of-subspace error
    IE_j = ||Pi h_j||^2 * RE_j = (h_j^T b_j projections) - (h_j^T b_j)^2
    RE_j = 1 - (h_j^T b_j)^2 / ||Pi h_j||^2           rotation error

# Custom — Context7 found no library equivalent (paper Theorem 1 error decomposition)
"""

from __future__ import annotations
import numpy as np


def compute_finite_errors(
    h_j: np.ndarray,
    b: np.ndarray,
    j: int,
    tol: float = 1e-15,
) -> dict[str, float]:
    """
    Compute the finite-sample principal-direction error decomposition for factor j.

    Parameters
    ----------
    h_j : np.ndarray, shape (p,)
        j-th sample eigenvector in asset space (unit-normalized).
    b : np.ndarray, shape (p, k)
        Population factor directions; b[:, i] is the i-th population eigenvector.
    j : int
        Factor index (0-based) identifying which population direction b[:,j] is target.
    tol : float
        Numerical tolerance for near-zero denominators.

    Returns
    -------
    dict with keys: TE, OE, IE, RE
        All values in [0, 1].
    """
    # Coordinates of h_j projected onto population factor subspace
    coords = b.T @ h_j  # k-vector: coords[i] = b_i^T h_j

    proj_norm_sq = float(np.dot(coords, coords))  # ||Pi h_j||^2 = sum_i (b_i^T h_j)^2
    proj_norm_sq = np.clip(proj_norm_sq, 0.0, 1.0)  # numerical safety

    alignment_sq = float(coords[j] ** 2)  # (h_j^T b_j)^2

    TE = 1.0 - alignment_sq
    OE = 1.0 - proj_norm_sq
    OE = max(OE, 0.0)  # numerical clip

    if proj_norm_sq > tol:
        RE = 1.0 - alignment_sq / proj_norm_sq
        RE = float(np.clip(RE, 0.0, 1.0))
    else:
        RE = 0.0

    IE = proj_norm_sq * RE  # = proj_norm_sq - alignment_sq

    # Enforce IE >= 0 numerically
    IE = max(IE, 0.0)

    return {"TE": TE, "OE": OE, "IE": IE, "RE": RE}


def verify_decomposition(
    TE: float,
    OE: float,
    IE: float,
    tol: float = 1e-10,
) -> bool:
    """
    Check the pathwise identity TE = OE + IE within numerical tolerance.

    Parameters
    ----------
    TE, OE, IE : float
        Error components.
    tol : float
        Maximum allowed absolute deviation.

    Returns
    -------
    bool
        True if the identity holds.
    """
    return abs(TE - (OE + IE)) < tol


def compute_all_finite_errors(
    h: np.ndarray,
    b: np.ndarray,
    k: int,
) -> dict[str, np.ndarray]:
    """
    Compute finite errors for all k factors at once.

    Parameters
    ----------
    h : np.ndarray, shape (p, k)
        Sample eigenvectors.
    b : np.ndarray, shape (p, k)
        Population eigenvectors.
    k : int
        Number of factors.

    Returns
    -------
    dict with keys 'TE', 'OE', 'IE', 'RE': each np.ndarray of shape (k,).
    """
    # Coordinate matrix: coords[i, j] = b[:,i]^T h[:,j]
    # We want for each j: the full coordinate vector b^T h[:,j]
    coords_matrix = b.T @ h  # k x k: coords_matrix[i, j] = b_i^T h_j

    proj_norm_sq = np.clip(np.sum(coords_matrix ** 2, axis=0), 0.0, 1.0)  # k
    alignment_sq = np.clip(np.diag(coords_matrix) ** 2, 0.0, 1.0)         # k

    TE = 1.0 - alignment_sq
    OE = np.clip(1.0 - proj_norm_sq, 0.0, 1.0)

    RE = np.where(
        proj_norm_sq > 1e-15,
        np.clip(1.0 - alignment_sq / np.maximum(proj_norm_sq, 1e-15), 0.0, 1.0),
        0.0,
    )
    IE = np.clip(proj_norm_sq * RE, 0.0, 1.0)

    return {"TE": TE, "OE": OE, "IE": IE, "RE": RE}
