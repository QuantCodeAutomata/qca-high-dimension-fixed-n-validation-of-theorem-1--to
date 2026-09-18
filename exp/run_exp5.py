"""
Experiment 5 — Constructive illustration of Theorem 3 (Appendix B).

Non-estimability of in-subspace rotation error from data alone.
Demonstrates that many admissible factor covariance matrices Σ_f^O are
compatible with the same observed Y, while rotation errors RE_j vary widely.

Usage:
    python exp/run_exp5.py
"""

from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import (
    K, P_FIXED, N_FIXED,
    FACTOR_DF, IDIO_DF, FACTOR_STDS_DAILY, IDIO_STD_DAILY,
    SIGMA_F, G_B, IDIO_VAR_DAILY,
    SEED_B, SEED_PATHS_BASE,
)
from src.simulation import (
    generate_loading_matrix, scale_for_target_std,
)
from src.pca_utils import compute_population_basis, compute_dual_eigensystem
from src.asymptotic import compute_asymptotic_errors, compute_N_matrix
from src.visualization import plot_exp5_nonidentifiability

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Number of random orthogonal matrices to sample
N_ORBIT = 5_000
# Single path parameters
P_EXP5 = P_FIXED    # 3000
N_EXP5 = N_FIXED    # 63
PATH_ID = 0          # single realized path


def random_orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Sample a uniformly random orthogonal matrix O in O(k) via QR decomposition.

    The diagonal of R is adjusted to ensure det(Q) = ±1 without bias.

    Parameters
    ----------
    k : int
        Matrix dimension.
    rng : np.random.Generator

    Returns
    -------
    np.ndarray, shape (k, k)
        Orthogonal matrix (det = ±1).
    """
    M = rng.standard_normal((k, k))
    Q, R = np.linalg.qr(M)
    # Adjust sign so Q is Haar-distributed on O(k)
    signs = np.sign(np.diag(R))
    Q = Q * signs[np.newaxis, :]
    return Q


def build_admissible_Sigma_f(
    O: np.ndarray,
    Lambda: np.ndarray,
    G_B_mat: np.ndarray,
) -> np.ndarray:
    """
    Construct an admissible factor covariance Σ_O = G_B^(-1/2) O^T Λ O G_B^(-1/2).

    This preserves the eigenvalues of K = Σ_f^(1/2) G_B Σ_f^(1/2) across the orbit.

    Parameters
    ----------
    O : np.ndarray, shape (k, k)
        Orthogonal matrix.
    Lambda : np.ndarray, shape (k, k)
        Diagonal matrix of fixed eigenvalues of K.
    G_B_mat : np.ndarray, shape (k, k)
        Limiting loading Gram (diagonal).

    Returns
    -------
    np.ndarray, shape (k, k)
    """
    G_B_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(G_B_mat)))
    Sigma_O = G_B_inv_sqrt @ O.T @ Lambda @ O @ G_B_inv_sqrt
    return Sigma_O


def compute_rotation_on_orbit(
    O: np.ndarray,
    M_hat: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute asymptotic rotation error RE_j(O) for a given orthogonal matrix O.

    N(Σ_O) = O M_hat O^T
    nu_j(O) = j-th eigenvector of N(Σ_O) ordered by descending eigenvalue
    RE_j(O) = 1 - (nu_j(O)^T e_j)^2

    Parameters
    ----------
    O : np.ndarray, shape (k, k)
    M_hat : np.ndarray, shape (k, k)
        Fixed matrix G_B^(1/2) (F F^T / n) G_B^(1/2).
    k : int

    Returns
    -------
    RE : np.ndarray, shape (k,)
    lambda_j : np.ndarray, shape (k,)
    """
    N_O = O @ M_hat @ O.T  # k x k symmetric
    eigvals, eigvecs = np.linalg.eigh(N_O)
    idx = np.argsort(eigvals)[::-1]
    lambda_j = eigvals[idx]
    nu = eigvecs[:, idx]

    e = np.eye(k)
    RE = np.array([1.0 - float(nu[:, j] @ e[:, j]) ** 2 for j in range(k)])
    RE = np.clip(RE, 0.0, 1.0)

    return RE, lambda_j


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Exp 5 — Non-estimability of rotation error (Theorem 3)\n")

    # ── 1. Generate one fixed loading matrix and one realized path ──
    from src.constants import P_MAX
    print(f"Generating loading matrix B (p_max={P_MAX}) …")
    B_full = generate_loading_matrix(P_MAX, K, SEED_B)
    B_p = B_full[:P_EXP5, :]  # p x k

    print(f"Generating single realized path (path_id={PATH_ID}) …")
    rng_path = np.random.default_rng(SEED_PATHS_BASE + PATH_ID)
    F = np.empty((K, N_EXP5), dtype=np.float64)
    for j in range(K):
        c = scale_for_target_std(FACTOR_DF, float(FACTOR_STDS_DAILY[j]))
        F[j, :] = rng_path.standard_t(df=FACTOR_DF, size=N_EXP5) * c
    c_z = scale_for_target_std(IDIO_DF, IDIO_STD_DAILY)
    Z = rng_path.standard_t(df=IDIO_DF, size=(P_EXP5, N_EXP5)) * c_z
    Y = B_p @ F + Z  # p x n

    # ── 2. Compute observable sample quantities (fixed throughout orbit) ──
    print("Computing fixed observable quantities …")
    theta, w, h, all_eigvals = compute_dual_eigensystem(Y, N_EXP5, P_EXP5, K)
    print(f"  Sample eigenvalues theta = {theta.round(6)}")

    # ── 3. Compute M_hat = G_B^(1/2) (F F^T / n) G_B^(1/2) ──
    M_hat = compute_N_matrix(F, G_B, N_EXP5)
    print(f"  M_hat eigenvalues = {np.linalg.eigvalsh(M_hat)[::-1].round(6)}")

    # ── 4. Baseline Sigma_f and its K-eigenvalues ──
    # K_mat = Sigma_f^(1/2) G_B Sigma_f^(1/2) — diagonal
    Sigma_f_sqrt = np.diag(np.sqrt(np.diag(SIGMA_F)))
    G_B_sqrt = np.diag(np.sqrt(np.diag(G_B)))
    K_mat = Sigma_f_sqrt @ G_B @ Sigma_f_sqrt  # diagonal for diagonal case
    k_eigvals = np.sort(np.diag(K_mat))[::-1]  # descending
    Lambda = np.diag(k_eigvals)                  # fixed K eigenvalues
    print(f"  K eigenvalues (fixed): {k_eigvals.round(8)}")

    # Fixed OE values (invariant across orbit since lambda_j invariant)
    asym_baseline = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, N_EXP5, K)
    OE_fixed = asym_baseline["OE"]
    lambda_fixed = asym_baseline["lambda_j"]
    print(f"  Fixed OE values: {OE_fixed.round(4)}")

    # ── 5. Sample orbit of orthogonal matrices and compute RE ──
    print(f"\nSampling {N_ORBIT} random orthogonal matrices from O(3) …")
    rng_orbit = np.random.default_rng(9999)

    records = []
    for orbit_id in range(N_ORBIT):
        O = random_orthogonal(K, rng_orbit)
        RE, lam_j = compute_rotation_on_orbit(O, M_hat, K)

        # Invariance checks: lambda should equal fixed lambda values
        # (non-zero eigenvalues of N(O) = O M_hat O^T equal those of M_hat)
        # Check: eigenvalues of N_O = O M_hat O^T are same as eigenvalues of M_hat
        lam_sorted_O = np.sort(lam_j)[::-1]
        lam_fixed_sorted = np.sort(lambda_fixed)[::-1]

        for j in range(K):
            IE_j = (N_EXP5 * lam_sorted_O[j] / (N_EXP5 * lam_sorted_O[j] + IDIO_VAR_DAILY)) * RE[j]
            TE_j = OE_fixed[j] + IE_j

            records.append({
                "orbit_id": orbit_id,
                "factor":   j,
                "re":       float(RE[j]),
                "ie":       float(IE_j),
                "te":       float(TE_j),
                "oe":       float(OE_fixed[j]),
                "lambda_j": float(lam_sorted_O[j]),
            })

    df = pd.DataFrame(records)

    # ── 6. Invariance checks ──
    print("\n── Invariance Checks ──")
    # OE should be exactly the same across orbit (it depends only on lambda_j
    # and delta^2, and eigenvalues of N(O) = O M_hat O^T equal those of M_hat)
    for j in range(K):
        oe_vals = df[df["factor"] == j]["oe"].values
        lam_vals = df[df["factor"] == j]["lambda_j"].values
        print(f"  Factor {j+1}: OE range [{oe_vals.min():.6f}, {oe_vals.max():.6f}]  "
              f"(should be constant ≈ {OE_fixed[j]:.6f})")
        print(f"  Factor {j+1}: lambda range [{lam_vals.min():.6f}, {lam_vals.max():.6f}]")

    # RE range should be broad
    print("\n── Rotation Error Range (non-identifiability evidence) ──")
    for j in range(K):
        re_vals = df[df["factor"] == j]["re"].values
        print(f"  Factor {j+1}: RE range [{re_vals.min():.4f}, {re_vals.max():.4f}], "
              f"mean={re_vals.mean():.4f}, std={re_vals.std():.4f}")

    # ── 7. Save results ──
    df.to_parquet(RESULTS_DIR / "exp5_results.parquet", index=False)
    print(f"\nSaved results to {RESULTS_DIR / 'exp5_results.parquet'}")

    # ── 8. Plot ──
    plot_exp5_nonidentifiability(df, RESULTS_DIR / "exp5_figure5.png")

    # ── 9. Summary ──
    print("\n── Summary: RE spans broad range while OE is constant ──")
    for j in range(K):
        sub = df[df["factor"] == j]
        print(f"  Factor {j+1}: OE={sub['oe'].iloc[0]:.4f} (fixed)  "
              f"RE ∈ [{sub['re'].min():.4f}, {sub['re'].max():.4f}]  "
              f"IE ∈ [{sub['ie'].min():.4f}, {sub['ie'].max():.4f}]")


if __name__ == "__main__":
    main()
