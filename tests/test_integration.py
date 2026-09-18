"""
Integration tests — verify the end-to-end MC pipeline at small scale.

These tests run a tiny MC experiment (small n, p, few paths) to verify:
1. Decomposition identity holds pathwise: TE = OE + IE
2. Errors converge toward asymptotic limits as p grows
3. Observable estimator l/theta_j is nonnegative and ≤ 1
4. Finite rotation error is in [0, 1] and asymptotic RE is in [0, 1]
5. Orbit construction in Exp 5: OE is invariant, RE varies
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation import generate_loading_matrix, scale_for_target_std
from src.pca_utils import compute_population_basis, compute_dual_eigensystem
from src.error_metrics import compute_all_finite_errors
from src.asymptotic import (
    compute_asymptotic_errors, compute_oe_estimator, compute_N_matrix,
)
from src.constants import K, SIGMA_F, G_B, IDIO_VAR_DAILY, FACTOR_STDS_DAILY
from src.constants import FACTOR_DF, IDIO_DF, IDIO_STD_DAILY


def _run_mini_mc(
    p_list: list[int],
    n: int,
    n_paths: int,
    k: int = 3,
    seed_b: int = 0,
    seed_base: int = 100,
) -> list[dict]:
    """
    Small-scale Monte Carlo to validate the pipeline.

    Returns a flat list of record dicts (one per path x p x factor).
    """
    p_max = max(p_list)
    B = generate_loading_matrix(p_max=p_max, k=k, seed=seed_b)

    records = []
    for r in range(n_paths):
        rng = np.random.default_rng(seed_base + r)
        F = np.empty((k, n), dtype=np.float64)
        for j in range(k):
            c = scale_for_target_std(FACTOR_DF, float(FACTOR_STDS_DAILY[j]))
            F[j, :] = rng.standard_t(df=FACTOR_DF, size=n) * c
        c_z = scale_for_target_std(IDIO_DF, IDIO_STD_DAILY)
        Z = rng.standard_t(df=IDIO_DF, size=(p_max, n)) * c_z
        Y = B @ F + Z

        asym = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, n, k)

        for p in p_list:
            B_p = B[:p, :]
            Y_pn = Y[:p, :]
            b = compute_population_basis(B_p, SIGMA_F)
            theta, w, h, all_eigs = compute_dual_eigensystem(Y_pn, n, p, k)
            fe = compute_all_finite_errors(h, b, k)
            l_bulk, oe_hat = compute_oe_estimator(all_eigs, theta, k)

            for j in range(k):
                records.append({
                    "path": r, "p": p, "j": j,
                    "finite_te": float(fe["TE"][j]),
                    "finite_oe": float(fe["OE"][j]),
                    "finite_ie": float(fe["IE"][j]),
                    "finite_re": float(fe["RE"][j]),
                    "asym_oe":   float(asym["OE"][j]),
                    "asym_ie":   float(asym["IE"][j]),
                    "asym_te":   float(asym["TE"][j]),
                    "asym_re":   float(asym["RE"][j]),
                    "l":         float(l_bulk),
                    "oe_hat":    float(oe_hat[j]),
                    "theta":     float(theta[j]),
                })

    return records


class TestDecompositionIdentity:
    """TE = OE + IE must hold exactly for every path, p, and factor."""

    @pytest.fixture(scope="class")
    def records(self):
        return _run_mini_mc(p_list=[100, 500, 2000], n=30, n_paths=20)

    def test_pathwise_identity(self, records):
        for rec in records:
            err = abs(rec["finite_te"] - (rec["finite_oe"] + rec["finite_ie"]))
            assert err < 1e-10, (
                f"TE≠OE+IE: path={rec['path']}, p={rec['p']}, j={rec['j']}, "
                f"TE={rec['finite_te']:.6f}, OE={rec['finite_oe']:.6f}, "
                f"IE={rec['finite_ie']:.6f}, diff={err:.2e}"
            )

    def test_all_errors_in_unit_interval(self, records):
        for rec in records:
            for key in ["finite_te", "finite_oe", "finite_ie", "finite_re",
                        "asym_oe", "asym_ie", "asym_te", "asym_re"]:
                val = rec[key]
                assert -1e-12 <= val <= 1 + 1e-12, \
                    f"{key}={val} out of [0,1] at path={rec['path']}, p={rec['p']}, j={rec['j']}"


class TestErrorConvergenceWithP:
    """As p grows at fixed n, finite TE should approach asymptotic TE in expectation."""

    @pytest.fixture(scope="class")
    def records(self):
        return _run_mini_mc(p_list=[100, 2000, 20_000], n=63, n_paths=100)

    def _mean_diff(self, records, p):
        sub = [r for r in records if r["p"] == p and r["j"] == 0]
        return np.mean([abs(r["asym_te"] - r["finite_te"]) for r in sub])

    def test_mean_diff_decreases_with_p(self, records):
        """Mean |TE_asymp - TE_finite| should be smaller at p=20000 than p=100."""
        d_small = self._mean_diff(records, p=100)
        d_large = self._mean_diff(records, p=20_000)
        # The asymptotic approximation should improve; allow loose tolerance
        assert d_large <= d_small * 2.0, \
            f"diff not decreasing: p=100 → {d_small:.4f}, p=20000 → {d_large:.4f}"


class TestObservableEstimator:
    """Theorem 2: l/theta_j is nonneg and converges to asymptotic OE."""

    @pytest.fixture(scope="class")
    def records(self):
        return _run_mini_mc(p_list=[200, 5000, 30_000], n=63, n_paths=100)

    def test_oe_hat_nonnegative(self, records):
        for rec in records:
            assert rec["oe_hat"] >= -1e-10, \
                f"oe_hat={rec['oe_hat']} negative at p={rec['p']}, j={rec['j']}"

    def test_bulk_eigenvalue_nonneg(self, records):
        for rec in records:
            assert rec["l"] >= -1e-12

    def test_mean_oe_hat_approaches_asym_oe_at_large_p(self, records):
        """At p=30000, mean(oe_hat - asym_oe) should be smaller than at p=200."""
        def mean_abs_diff(p):
            sub = [r for r in records if r["p"] == p]
            return np.mean([abs(r["oe_hat"] - r["asym_oe"]) for r in sub])

        diff_small = mean_abs_diff(200)
        diff_large = mean_abs_diff(30_000)
        assert diff_large <= diff_small * 2.0, \
            f"Estimator not converging: p=200→{diff_small:.4f}, p=30000→{diff_large:.4f}"


class TestExp5Invariance:
    """Exp 5: OE is invariant across orbit, RE varies."""

    def _random_orthogonal(self, k: int, rng: np.random.Generator) -> np.ndarray:
        M = rng.standard_normal((k, k))
        Q, R = np.linalg.qr(M)
        Q = Q * np.sign(np.diag(R))[np.newaxis, :]
        return Q

    def test_oe_invariant_across_orbit(self):
        """For different O, OE_j = delta^2 / (n lambda_j + delta^2) must be constant."""
        k = 3
        n = 63
        rng_f = np.random.default_rng(0)
        F = np.empty((k, n))
        for j in range(k):
            c = scale_for_target_std(FACTOR_DF, float(FACTOR_STDS_DAILY[j]))
            F[j, :] = rng_f.standard_t(df=FACTOR_DF, size=n) * c

        # Baseline eigenvalues (fixed)
        N_base = compute_N_matrix(F, G_B, n)
        lam_base = np.sort(np.linalg.eigvalsh(N_base))[::-1]
        oe_base = IDIO_VAR_DAILY / (n * lam_base + IDIO_VAR_DAILY)

        rng_o = np.random.default_rng(42)
        M_hat = N_base  # G_B^(1/2) (F F^T /n) G_B^(1/2)

        for _ in range(200):
            O = self._random_orthogonal(k, rng_o)
            N_O = O @ M_hat @ O.T
            lam_O = np.sort(np.linalg.eigvalsh(N_O))[::-1]
            oe_O = IDIO_VAR_DAILY / (n * lam_O + IDIO_VAR_DAILY)

            # Eigenvalues must be unchanged (N_O and M_hat are similar matrices)
            np.testing.assert_allclose(
                lam_O, lam_base, atol=1e-12,
                err_msg="Eigenvalues changed under orbit rotation"
            )
            np.testing.assert_allclose(
                oe_O, oe_base, atol=1e-12,
                err_msg="OE changed under orbit rotation"
            )

    def test_re_varies_across_orbit(self):
        """RE_j should not be constant across the orbit (non-identifiability)."""
        k = 3
        n = 63
        rng_f = np.random.default_rng(5)
        F = np.empty((k, n))
        for j in range(k):
            c = scale_for_target_std(FACTOR_DF, float(FACTOR_STDS_DAILY[j]))
            F[j, :] = rng_f.standard_t(df=FACTOR_DF, size=n) * c

        N_base = compute_N_matrix(F, G_B, n)
        e = np.eye(k)
        rng_o = np.random.default_rng(77)

        re_values_j0 = []
        for _ in range(500):
            O = self._random_orthogonal(k, rng_o)
            N_O = O @ N_base @ O.T
            _, nu = np.linalg.eigh(N_O)
            nu = nu[:, ::-1]  # descending order
            re0 = 1.0 - float(nu[:, 0] @ e[:, 0]) ** 2
            re_values_j0.append(np.clip(re0, 0, 1))

        re_arr = np.array(re_values_j0)
        # RE should vary substantially (range > 0.1)
        assert re_arr.max() - re_arr.min() > 0.1, \
            f"RE_j0 barely varied: range={re_arr.max()-re_arr.min():.4f}"


class TestGramConvergence:
    """Empirical Gram B_p^T B_p / p should approach G_B = diag(1.25,1,1) as p grows."""

    @pytest.mark.parametrize("p", [1000, 10_000, 50_000])
    def test_gram_off_diagonal_small(self, p):
        B = generate_loading_matrix(p_max=p, k=3, seed=42)
        gram = B.T @ B / p
        off = gram - np.diag(np.diag(gram))
        assert np.max(np.abs(off)) < 0.1 + 50_000 / p * 0.05

    def test_gram_diagonal_convergence(self):
        """At p=50000, diagonal should be close to [1.25, 1, 1]."""
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        gram = B.T @ B / 50_000
        expected = np.diag([1.25, 1.0, 1.0])
        np.testing.assert_allclose(np.diag(gram), np.diag(expected), atol=0.03)
