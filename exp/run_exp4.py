"""
Experiment 4 — Fixed-p sensitivity to sample size n.

Validates asymptotic error behavior and out-of-subspace dominance
at fixed p=3000, varying n from 20 to 250 (Figure 4, Table 2).

Usage:
    python exp/run_exp4.py
"""

from __future__ import annotations
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import (
    K, P_FIXED, N_MAX, PATHS, N_GRID,
    FACTOR_DF, IDIO_DF, FACTOR_STDS_DAILY, IDIO_STD_DAILY,
    SIGMA_F, G_B, IDIO_VAR_DAILY,
    SEED_B, SEED_PATHS_BASE,
)
from src.simulation import generate_loading_matrix
from src.pca_utils import compute_population_basis, compute_dual_eigensystem
from src.error_metrics import compute_all_finite_errors
from src.asymptotic import compute_asymptotic_errors
from src.visualization import plot_exp4_figure4, plot_exp4_table2

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _process_one_path_vary_n(
    path_id: int,
    B_p: np.ndarray,
    b_pop: np.ndarray,
    n_grid: list[int],
    k: int,
    Sigma_f: np.ndarray,
    G_B_mat: np.ndarray,
    delta_sq: float,
    p_fixed: int,
    factor_df: int,
    factor_stds: np.ndarray,
    idio_df: int,
    idio_std: float,
    seed_base: int,
) -> list[dict]:
    """Process one MC path for experiment 4 (vary n at fixed p)."""
    from src.simulation import scale_for_target_std

    n_max_local = max(n_grid)
    rng = np.random.default_rng(seed_base + path_id)

    # Factor returns: k x n_max_local
    F_full = np.empty((k, n_max_local), dtype=np.float64)
    for j in range(k):
        c = scale_for_target_std(factor_df, float(factor_stds[j]))
        F_full[j, :] = rng.standard_t(df=factor_df, size=n_max_local) * c

    # Idiosyncratic returns: p_fixed x n_max_local
    c_z = scale_for_target_std(idio_df, idio_std)
    Z = rng.standard_t(df=idio_df, size=(p_fixed, n_max_local)) * c_z

    Y_full = B_p @ F_full + Z  # p_fixed x n_max_local

    records = []
    for n in n_grid:
        F_n = F_full[:, :n]    # k x n
        Y_pn = Y_full[:, :n]   # p_fixed x n

        # Asymptotic quantities
        asym = compute_asymptotic_errors(F_n, G_B_mat, delta_sq, n, k)

        # Dual eigensystem
        theta, w, h, all_eigvals = compute_dual_eigensystem(Y_pn, n, p_fixed, k)

        # Finite total error
        fe = compute_all_finite_errors(h, b_pop, k)

        for j in range(k):
            records.append({
                "path_id":       path_id,
                "n":             n,
                "p":             p_fixed,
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
                "diff_te":       float(asym["TE"][j] - fe["TE"][j]),
            })

    return records


def run_mc_vary_n(n_jobs: int = -1) -> pd.DataFrame:
    """Run Monte Carlo for experiment 4."""
    print("=" * 60)
    print("Exp 4 — Generating loading matrix B …")
    from src.constants import P_MAX
    B_full = generate_loading_matrix(P_MAX, K, SEED_B)
    B_p = B_full[:P_FIXED, :]  # p_fixed x k
    print(f"  B_p shape: {B_p.shape}, "
          f"empirical Gram: {np.diag(B_p.T @ B_p / P_FIXED).round(4)}")

    # Compute population basis once (fixed p=3000, fixed Sigma_f)
    b_pop = compute_population_basis(B_p, SIGMA_F)

    print(f"\nRunning MC: {PATHS} paths × {len(N_GRID)} n-values × {K} factors")
    print(f"  p_fixed={P_FIXED}, n_grid={N_GRID}")
    t0 = time.time()

    kwargs = dict(
        B_p=B_p,
        b_pop=b_pop,
        n_grid=N_GRID,
        k=K,
        Sigma_f=SIGMA_F,
        G_B_mat=G_B,
        delta_sq=IDIO_VAR_DAILY,
        p_fixed=P_FIXED,
        factor_df=FACTOR_DF,
        factor_stds=FACTOR_STDS_DAILY,
        idio_df=IDIO_DF,
        idio_std=IDIO_STD_DAILY,
        seed_base=SEED_PATHS_BASE,
    )

    results_nested = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(_process_one_path_vary_n)(path_id=r, **kwargs)
        for r in range(PATHS)
    )

    elapsed = time.time() - t0
    print(f"\nMC finished in {elapsed:.1f}s")

    all_records = [rec for path_recs in results_nested for rec in path_recs]
    df = pd.DataFrame(all_records)
    return df


def compute_oe_share_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Table 2: out-of-subspace share of predicted error (%).
    share_j(n) = 100 * mean(OE_j) / mean(TE_j)
    """
    rows = []
    for f_idx in range(K):
        sub = df[df["factor"] == f_idx]
        for n in sorted(df["n"].unique()):
            n_sub = sub[sub["n"] == n]
            mean_oe = n_sub["asymptotic_oe"].mean()
            mean_te = n_sub["asymptotic_te"].mean()
            share = 100.0 * mean_oe / mean_te if mean_te > 0 else np.nan
            rows.append({"factor": f_idx, "n": n, "oe_share_pct": share})
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = run_mc_vary_n(n_jobs=-1)

    raw_path = RESULTS_DIR / "exp4_results.parquet"
    df.to_parquet(raw_path, index=False)
    print(f"\nSaved raw results to {raw_path}")

    # Validation
    print("\n── Validation Checks ──")
    identity_err = (df["finite_te"] - (df["finite_oe"] + df["finite_ie"])).abs()
    print(f"  TE=OE+IE max deviation: {identity_err.max():.2e}")
    assert identity_err.max() < 1e-8, "Decomposition identity violated!"

    # Summary
    agg = df.groupby(["n", "factor"])[["finite_te", "asymptotic_oe",
                                        "asymptotic_ie", "asymptotic_te"]].mean().round(4)
    print("\n── MC Mean Errors by n and factor ──")
    print(agg.to_string())

    # Table 2: out-of-subspace shares
    share_df = compute_oe_share_table(df)
    print("\n── Table 2: OE share of predicted error (%) ──")
    pivot = share_df.pivot(index="factor", columns="n", values="oe_share_pct")
    pivot.index = [f"Factor {f+1}" for f in pivot.index]
    print(pivot.round(1).to_string())

    share_df.to_csv(RESULTS_DIR / "exp4_table2.csv", index=False)
    print(f"Table 2 saved to {RESULTS_DIR / 'exp4_table2.csv'}")

    # Figures
    plot_exp4_figure4(df, RESULTS_DIR / "exp4_figure4.png")
    plot_exp4_table2(share_df, RESULTS_DIR / "exp4_table2_heatmap.png")


if __name__ == "__main__":
    main()
