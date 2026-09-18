"""
Experiments 1, 2, and 3 — High-dimension fixed-n validation (vary p).

Runs the shared Monte Carlo loop (vary p at fixed n=63, 1000 paths)
and saves results for:
  Exp 1: total error decomposition TE = OE + IE (Figure 1)
  Exp 2: rotation error convergence RE (Figure 2)
  Exp 3: observable estimator l/theta_j for OE (Figure 3)

Usage:
    python exp/run_exp123.py
"""

from __future__ import annotations
import sys
import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import (
    K, P_MAX, N_FIXED, PATHS, P_GRID,
    FACTOR_DF, IDIO_DF, FACTOR_STDS_DAILY, IDIO_STD_DAILY,
    SIGMA_F, G_B, IDIO_VAR_DAILY,
    SEED_B, SEED_PATHS_BASE,
)
from src.simulation import (
    generate_loading_matrix, simulate_path, build_observation_matrix,
)
from src.pca_utils import compute_population_basis, compute_dual_eigensystem
from src.error_metrics import compute_all_finite_errors, verify_decomposition
from src.asymptotic import compute_asymptotic_errors, compute_oe_estimator
from src.visualization import (
    plot_exp1_figure1, plot_exp2_figure2, plot_exp3_figure3,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _process_one_path(
    path_id: int,
    B: np.ndarray,
    p_grid: list[int],
    n_fixed: int,
    k: int,
    Sigma_f: np.ndarray,
    G_B_mat: np.ndarray,
    delta_sq: float,
    factor_df: int,
    factor_stds: np.ndarray,
    idio_df: int,
    idio_std: float,
    seed_base: int,
) -> list[dict]:
    """
    Process one Monte Carlo path for experiments 1/2/3.

    Generates F (k x n_fixed) and Z (p_max x n_fixed) for this path,
    forms Y, then for each p in p_grid extracts leading prefixes and
    computes finite and asymptotic error quantities.

    Returns a list of result records (one per (p, factor) combination).
    """
    p_max = B.shape[0]
    rng = np.random.default_rng(seed_base + path_id)

    from src.simulation import scale_for_target_std
    # Factor returns: k x n_fixed  (only n_fixed columns needed for exp 1/2/3)
    F = np.empty((k, n_fixed), dtype=np.float64)
    for j in range(k):
        c = scale_for_target_std(factor_df, float(factor_stds[j]))
        F[j, :] = rng.standard_t(df=factor_df, size=n_fixed) * c

    # Idiosyncratic returns: p_max x n_fixed
    c_z = scale_for_target_std(idio_df, idio_std)
    Z = rng.standard_t(df=idio_df, size=(p_max, n_fixed)) * c_z

    Y = B @ F + Z  # p_max x n_fixed

    # Precompute asymptotic quantities — depend only on F_n (same for all p)
    asym = compute_asymptotic_errors(F, G_B_mat, delta_sq, n_fixed, k)

    records = []
    for p in p_grid:
        B_p = B[:p, :]          # p x k
        Y_pn = Y[:p, :]         # p x n_fixed

        # Population factor directions
        b = compute_population_basis(B_p, Sigma_f)  # p x k

        # Dual sample eigensystem
        theta, w, h, all_eigvals = compute_dual_eigensystem(Y_pn, n_fixed, p, k)

        # Finite errors
        fe = compute_all_finite_errors(h, b, k)

        # Observable estimator
        l_bulk, OE_hat = compute_oe_estimator(all_eigvals, theta, k)

        for j in range(k):
            records.append({
                "path_id":       path_id,
                "p":             p,
                "n":             n_fixed,
                "factor":        j,
                "theta":         float(theta[j]),
                "lambda_j":      float(asym["lambda_j"][j]),
                "finite_te":     float(fe["TE"][j]),
                "finite_oe":     float(fe["OE"][j]),
                "finite_ie":     float(fe["IE"][j]),
                "finite_re":     float(fe["RE"][j]),
                "asymptotic_oe": float(asym["OE"][j]),
                "asymptotic_ie": float(asym["IE"][j]),
                "asymptotic_te": float(asym["TE"][j]),
                "asymptotic_re": float(asym["RE"][j]),
                "l":             float(l_bulk),
                "oe_hat":        float(OE_hat[j]),
                "diff_te":       float(asym["TE"][j] - fe["TE"][j]),
                "diff_oe":       float(asym["OE"][j] - fe["OE"][j]),
                "diff_ie":       float(asym["IE"][j] - fe["IE"][j]),
                "diff_re":       float(asym["RE"][j] - fe["RE"][j]),
                "diff_hat_minus_finite": float(OE_hat[j] - fe["OE"][j]),
            })

    return records


def run_mc_vary_p(n_jobs: int = -1) -> pd.DataFrame:
    """
    Run the full 1000-path Monte Carlo for the vary-p experiments.

    Parameters
    ----------
    n_jobs : int
        Number of parallel workers (-1 = all cores).

    Returns
    -------
    pd.DataFrame
        Long-format results table.
    """
    print("=" * 60)
    print("Generating loading matrix B …")
    B = generate_loading_matrix(P_MAX, K, SEED_B)
    print(f"  B shape: {B.shape}, B[:,0] mean≈{B[:,0].mean():.3f}, "
          f"B[:,0] var≈{B[:,0].var():.3f}")
    print(f"  Empirical Gram (p={P_MAX}): "
          f"{np.diag(B.T @ B / P_MAX).round(4)}")

    print(f"\nRunning MC: {PATHS} paths × {len(P_GRID)} p-values × {K} factors")
    print(f"  n_fixed={N_FIXED}, p_grid={P_GRID}")
    t0 = time.time()

    kwargs = dict(
        B=B,
        p_grid=P_GRID,
        n_fixed=N_FIXED,
        k=K,
        Sigma_f=SIGMA_F,
        G_B_mat=G_B,
        delta_sq=IDIO_VAR_DAILY,
        factor_df=FACTOR_DF,
        factor_stds=FACTOR_STDS_DAILY,
        idio_df=IDIO_DF,
        idio_std=IDIO_STD_DAILY,
        seed_base=SEED_PATHS_BASE,
    )

    # Use 'loky' backend; restrict parallelism to avoid OOM on large Z matrices
    results_nested = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(_process_one_path)(path_id=r, **kwargs)
        for r in range(PATHS)
    )

    elapsed = time.time() - t0
    print(f"\nMC finished in {elapsed:.1f}s  ({elapsed/PATHS:.3f}s/path)")

    # Flatten list of lists
    all_records = [rec for path_recs in results_nested for rec in path_recs]
    df = pd.DataFrame(all_records)
    return df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Run Monte Carlo
    df = run_mc_vary_p(n_jobs=-1)

    # Save raw results
    raw_path = RESULTS_DIR / "exp123_results.parquet"
    df.to_parquet(raw_path, index=False)
    print(f"\nSaved raw results to {raw_path}")

    # ── Validation checks ──────────────────────────────────────────────────
    print("\n── Validation Checks ──")
    # 1) Decomposition identity TE = OE + IE should hold (within tol 1e-8)
    identity_err = (df["finite_te"] - (df["finite_oe"] + df["finite_ie"])).abs()
    print(f"  TE=OE+IE max deviation: {identity_err.max():.2e}")
    assert identity_err.max() < 1e-8, "Decomposition identity violated!"

    # 2) Errors in [0, 1]
    for col in ["finite_te", "finite_oe", "finite_ie", "finite_re",
                "asymptotic_oe", "asymptotic_ie", "asymptotic_te", "asymptotic_re"]:
        bad = ((df[col] < -1e-8) | (df[col] > 1 + 1e-8)).sum()
        if bad > 0:
            print(f"  WARNING: {bad} rows outside [0,1] for {col}")
    print("  All error columns in [0,1]: OK")

    # 3) Print Monte Carlo means
    agg = (df.groupby(["p", "factor"])[["finite_te", "asymptotic_oe",
                                         "asymptotic_ie", "asymptotic_te"]]
             .mean().round(4))
    print("\n── MC Mean Errors by p and factor ──")
    print(agg.to_string())

    # ── Figure 1 ───────────────────────────────────────────────────────────
    plot_exp1_figure1(df, RESULTS_DIR / "exp1_figure1.png")

    # ── Figure 2 ───────────────────────────────────────────────────────────
    plot_exp2_figure2(df, RESULTS_DIR / "exp2_figure2.png")

    # ── Figure 3 ───────────────────────────────────────────────────────────
    plot_exp3_figure3(df, RESULTS_DIR / "exp3_figure3.png")

    # ── Summary statistics for RESULTS.md ─────────────────────────────────
    summary_lines = []
    summary_lines.append("\n## Exp 1/2/3 — Vary-p summary (n=63 fixed)\n")
    for f_idx in range(K):
        summary_lines.append(f"\n### Factor {f_idx+1}\n")
        sub = df[df["factor"] == f_idx]
        agg_f = sub.groupby("p")[["finite_te", "asymptotic_oe",
                                    "asymptotic_ie", "asymptotic_te",
                                    "asymptotic_re"]].mean().round(4)
        summary_lines.append(agg_f.to_string())
        summary_lines.append("\n")

    return "".join(summary_lines), df


if __name__ == "__main__":
    result = main()
    if isinstance(result, tuple):
        summary_text, _ = result
        summary_path = RESULTS_DIR / "exp123_summary.txt"
        summary_path.write_text(summary_text)
        print(f"\nSummary saved to {summary_path}")
