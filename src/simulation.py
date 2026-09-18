"""
Synthetic data generation for the high-dimension PCA validation experiments.

All random draws follow the paper's Section 8 calibration:
  - Loading matrix B: column 1 ~ N(1, 0.25), columns 2-3 ~ N(0, 1)
  - Factor returns F: independent scaled centered t_6 rows
  - Idiosyncratic returns Z: iid centered scaled t_5 entries
  - Observation matrix: Y = B @ F + Z

# Custom — Context7 found no library equivalent (paper Section 8 calibration)
"""

from __future__ import annotations
import numpy as np
from src.constants import (
    K, P_MAX, N_MAX,
    FACTOR_DF, IDIO_DF,
    FACTOR_STDS_DAILY, IDIO_STD_DAILY,
    SEED_B, SEED_PATHS_BASE,
)


def scale_for_target_std(df: int, target_std: float) -> float:
    """
    Compute the multiplicative scale factor to apply to standard Student-t
    draws so that the result has variance target_std^2.

    For X ~ t_df, Var(X) = df / (df - 2) for df > 2.
    Set Y = c * X, then Var(Y) = c^2 * df / (df - 2) = target_std^2
    => c = target_std / sqrt(df / (df - 2)).

    Parameters
    ----------
    df : int
        Degrees of freedom (must be > 2).
    target_std : float
        Desired standard deviation.

    Returns
    -------
    float
        Scale factor c.
    """
    assert df > 2, f"degrees of freedom must be > 2, got {df}"
    return target_std / np.sqrt(df / (df - 2))


def generate_loading_matrix(
    p_max: int = P_MAX,
    k: int = K,
    seed: int = SEED_B,
) -> np.ndarray:
    """
    Generate one fixed loading matrix B of shape (p_max, k).

    Column 1: iid Normal(mean=1, std=sqrt(0.25)=0.5)
    Columns 2..k: iid Normal(mean=0, std=1)

    This implies the limiting Gram G_B = diag(1.25, 1, ..., 1).

    Parameters
    ----------
    p_max : int
        Number of assets.
    k : int
        Number of latent factors.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Loading matrix of shape (p_max, k), dtype float64.
    """
    rng = np.random.default_rng(seed)
    B = np.empty((p_max, k), dtype=np.float64)
    # Column 0: Normal(1, 0.5) — variance 0.25, mean 1
    B[:, 0] = rng.normal(loc=1.0, scale=0.5, size=p_max)
    # Columns 1..k-1: Normal(0, 1)
    for j in range(1, k):
        B[:, j] = rng.normal(loc=0.0, scale=1.0, size=p_max)
    return B


def simulate_path(
    path_id: int,
    p_max: int = P_MAX,
    n_max: int = N_MAX,
    k: int = K,
    factor_df: int = FACTOR_DF,
    factor_stds: np.ndarray = FACTOR_STDS_DAILY,
    idio_df: int = IDIO_DF,
    idio_std: float = IDIO_STD_DAILY,
    seed_base: int = SEED_PATHS_BASE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate one Monte Carlo path: factor matrix F and idiosyncratic matrix Z.

    Factor returns: each row j of F is iid over time from scaled centered t_factor_df
    with target daily std factor_stds[j].

    Idiosyncratic returns: all entries of Z iid from scaled centered t_idio_df
    with target daily std idio_std.

    Parameters
    ----------
    path_id : int
        Path index (0-based); determines the random seed.
    p_max, n_max, k : int
        Dimensions.
    factor_df, idio_df : int
        Student-t degrees of freedom.
    factor_stds : np.ndarray
        Daily standard deviations for each factor (length k).
    idio_std : float
        Daily standard deviation for idiosyncratic returns.
    seed_base : int
        Base seed; path r uses seed seed_base + r.

    Returns
    -------
    F : np.ndarray, shape (k, n_max)
        Factor return matrix.
    Z : np.ndarray, shape (p_max, n_max)
        Idiosyncratic return matrix.
    """
    rng = np.random.default_rng(seed_base + path_id)

    # Factor returns: k x n_max
    F = np.empty((k, n_max), dtype=np.float64)
    for j in range(k):
        c = scale_for_target_std(factor_df, factor_stds[j])
        F[j, :] = rng.standard_t(df=factor_df, size=n_max) * c

    # Idiosyncratic returns: p_max x n_max
    c_z = scale_for_target_std(idio_df, idio_std)
    Z = rng.standard_t(df=idio_df, size=(p_max, n_max)) * c_z

    return F, Z


def build_observation_matrix(
    B: np.ndarray,
    F: np.ndarray,
    Z: np.ndarray,
) -> np.ndarray:
    """
    Form Y = B @ F + Z.

    Parameters
    ----------
    B : np.ndarray, shape (p_max, k)
    F : np.ndarray, shape (k, n_max)
    Z : np.ndarray, shape (p_max, n_max)

    Returns
    -------
    np.ndarray, shape (p_max, n_max)
    """
    return B @ F + Z


def extract_prefix(
    arr: np.ndarray,
    n_rows: int | None = None,
    n_cols: int | None = None,
) -> np.ndarray:
    """
    Extract leading row/column prefix from a 2D array.

    Parameters
    ----------
    arr : np.ndarray, shape (R, C)
    n_rows : int or None
        Number of leading rows to keep (None = all).
    n_cols : int or None
        Number of leading columns to keep (None = all).

    Returns
    -------
    np.ndarray, shape (n_rows, n_cols)
    """
    row_slice = slice(None) if n_rows is None else slice(0, n_rows)
    col_slice = slice(None) if n_cols is None else slice(0, n_cols)
    return arr[row_slice, col_slice]
