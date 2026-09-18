"""
Tests for src/asymptotic.py — Theorem 1 asymptotic error quantities.

Validates:
- compute_N_matrix: symmetry, PSD, correct formula
- compute_asymptotic_errors: ranges, OE monotone in lambda, TE=OE+IE,
    diagonal calibration special case
- compute_W0_eigenvalues: consistency with N matrix
- compute_oe_estimator: trace identity, ratio positivity
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.asymptotic import (
    compute_N_matrix,
    compute_asymptotic_errors,
    compute_W0_eigenvalues,
    compute_oe_estimator,
)
from src.constants import K, G_B, SIGMA_F, IDIO_VAR_DAILY, FACTOR_STDS_DAILY


def _random_F(k: int = 3, n: int = 63, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    stds = FACTOR_STDS_DAILY
    F = np.empty((k, n), dtype=np.float64)
    for j in range(k):
        c = stds[j] / np.sqrt(6 / 4)
        F[j, :] = rng.standard_t(df=6, size=n) * c
    return F


class TestComputeNMatrix:
    """Tests for N = G_B^(1/2) (F F^T / n) G_B^(1/2)."""

    def test_shape(self):
        F = _random_F(k=3, n=63)
        N = compute_N_matrix(F, G_B, 63)
        assert N.shape == (3, 3)

    def test_symmetric(self):
        F = _random_F()
        N = compute_N_matrix(F, G_B, 63)
        np.testing.assert_allclose(N, N.T, atol=1e-14)

    def test_positive_semidefinite(self):
        F = _random_F()
        N = compute_N_matrix(F, G_B, 63)
        eigvals = np.linalg.eigvalsh(N)
        assert eigvals[0] >= -1e-12

    def test_inferred_n(self):
        """n inferred from F.shape[1]."""
        F = _random_F(n=30)
        N1 = compute_N_matrix(F, G_B, 30)
        N2 = compute_N_matrix(F, G_B, None)
        np.testing.assert_allclose(N1, N2)

    def test_rank_k(self):
        """N has rank at most k."""
        F = _random_F(k=3, n=63)
        N = compute_N_matrix(F, G_B, 63)
        rank = np.linalg.matrix_rank(N)
        assert rank <= 3

    def test_formula_manual(self):
        """Check formula against manual computation."""
        F = _random_F(k=3, n=20)
        n = 20
        G_B_sqrt = np.diag(np.sqrt(np.diag(G_B)))
        FFT_n = (F @ F.T) / n
        N_expected = G_B_sqrt @ FFT_n @ G_B_sqrt
        N = compute_N_matrix(F, G_B, n)
        np.testing.assert_allclose(N, N_expected, atol=1e-14)

    def test_diagonal_G_B_simplification(self):
        """For diagonal G_B, N_ij = sqrt(G_ii G_jj) * (F_i @ F_j / n)."""
        F = _random_F(k=3, n=50)
        n = 50
        N = compute_N_matrix(F, G_B, n)
        g_diag = np.diag(G_B)
        for i in range(3):
            for j in range(3):
                expected = np.sqrt(g_diag[i] * g_diag[j]) * (F[i, :] @ F[j, :]) / n
                assert abs(N[i, j] - expected) < 1e-14


class TestComputeAsymptoticErrors:
    """Tests for full asymptotic error computation."""

    @pytest.fixture
    def typical_result(self):
        F = _random_F(seed=123)
        return compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, 63, K)

    def test_return_keys(self, typical_result):
        for key in ["lambda_j", "RE", "OE", "IE", "TE", "nu"]:
            assert key in typical_result

    def test_shapes(self, typical_result):
        for key in ["lambda_j", "RE", "OE", "IE", "TE"]:
            assert typical_result[key].shape == (K,)
        assert typical_result["nu"].shape == (K, K)

    def test_te_equals_oe_plus_ie(self, typical_result):
        """TE = OE + IE pathwise."""
        np.testing.assert_allclose(
            typical_result["TE"],
            typical_result["OE"] + typical_result["IE"],
            atol=1e-14,
        )

    def test_all_in_unit_interval(self, typical_result):
        for key in ["OE", "IE", "TE", "RE"]:
            vals = typical_result[key]
            assert np.all(vals >= -1e-12), f"{key} has negative values"
            assert np.all(vals <= 1 + 1e-12), f"{key} exceeds 1"

    def test_lambda_j_descending(self, typical_result):
        lam = typical_result["lambda_j"]
        assert all(lam[i] >= lam[i+1] - 1e-12 for i in range(K-1))

    def test_oe_decreasing_in_lambda(self):
        """OE_j = delta^2 / (n lambda_j + delta^2) decreases as lambda_j increases."""
        F1 = _random_F(seed=1)
        r1 = compute_asymptotic_errors(F1, G_B, IDIO_VAR_DAILY, 63, K)
        # OE should decrease for larger lambda
        oe = r1["OE"]
        lam = r1["lambda_j"]
        # Largest lambda → smallest OE
        assert oe[0] <= oe[1] + 1e-10
        assert oe[1] <= oe[2] + 1e-10

    def test_oe_formula(self):
        """OE_j = delta^2 / (n lambda_j + delta^2) checked directly."""
        F = _random_F(seed=7)
        n = 63
        result = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, n, K)
        lam = result["lambda_j"]
        oe_expected = IDIO_VAR_DAILY / (n * lam + IDIO_VAR_DAILY)
        np.testing.assert_allclose(result["OE"], oe_expected, rtol=1e-12)

    def test_nu_orthonormal(self, typical_result):
        """nu columns should be orthonormal."""
        nu = typical_result["nu"]
        np.testing.assert_allclose(nu.T @ nu, np.eye(K), atol=1e-12)

    def test_rotation_error_formula(self, typical_result):
        """RE_j = 1 - (nu_j^T e_j)^2, using canonical basis e_j."""
        nu = typical_result["nu"]
        e = np.eye(K)
        for j in range(K):
            expected = 1.0 - float(nu[:, j] @ e[:, j]) ** 2
            expected = np.clip(expected, 0.0, 1.0)
            assert abs(typical_result["RE"][j] - expected) < 1e-12

    def test_large_n_oe_small(self):
        """As n→∞ with fixed delta^2 and lambda, OE→0."""
        F = _random_F(seed=0, n=5000)
        result = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, 5000, K)
        assert np.all(result["OE"] < 0.01)

    def test_n_inferred(self):
        F = _random_F(n=40)
        r1 = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, 40, K)
        r2 = compute_asymptotic_errors(F, G_B, IDIO_VAR_DAILY, None, K)
        np.testing.assert_allclose(r1["OE"], r2["OE"])


class TestComputeW0Eigenvalues:
    def test_matches_N_eigenvalues(self):
        """W_0 = F^T G_B F / n has same nonzero eigenvalues as N."""
        F = _random_F()
        n = 63
        N = compute_N_matrix(F, G_B, n)
        N_evals = np.sort(np.linalg.eigvalsh(N))[::-1]
        w0_evals = compute_W0_eigenvalues(F, G_B, n)
        np.testing.assert_allclose(w0_evals, N_evals, atol=1e-12)

    def test_descending_order(self):
        F = _random_F()
        evals = compute_W0_eigenvalues(F, G_B, 63)
        assert all(evals[i] >= evals[i+1] - 1e-12 for i in range(K-1))

    def test_shape(self):
        F = _random_F()
        evals = compute_W0_eigenvalues(F, G_B, 63)
        assert evals.shape == (K,)


class TestComputeOeEstimator:
    """Tests for Theorem 2 observable estimator l/theta_j."""

    @pytest.fixture
    def sample_eigvals(self):
        rng = np.random.default_rng(0)
        Y = rng.standard_normal((500, 30))
        W = Y.T @ Y / (500 * 30)
        all_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        return all_evals

    def test_l_nonnegative(self, sample_eigvals):
        l, _ = compute_oe_estimator(sample_eigvals, sample_eigvals[:3], k=3)
        assert l >= 0

    def test_oe_hat_nonnegative(self, sample_eigvals):
        _, oe_hat = compute_oe_estimator(sample_eigvals, sample_eigvals[:3], k=3)
        assert np.all(oe_hat >= 0)

    def test_l_smaller_than_smallest_signal(self, sample_eigvals):
        """Bulk average should be smaller than k-th signal eigenvalue."""
        l, _ = compute_oe_estimator(sample_eigvals, sample_eigvals[:3], k=3)
        assert l <= sample_eigvals[2] + 1e-10

    def test_oe_hat_j_le_1_for_dominant_signals(self):
        """For strong signal eigenvalues, l/theta_j should be < 1."""
        rng = np.random.default_rng(0)
        p, n, k = 5000, 63, 3
        Y = rng.standard_normal((p, n))
        W = Y.T @ Y / (p * n)
        all_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        theta = all_evals[:k]
        l, oe_hat = compute_oe_estimator(all_evals, theta, k)
        # oe_hat = l/theta; for the top eigenvalue it should be < 1
        assert oe_hat[0] < 1.0

    def test_trace_consistency(self, sample_eigvals):
        """(n-k) * l + sum(top-k) = sum(all eigenvalues)."""
        k = 3
        l, _ = compute_oe_estimator(sample_eigvals, sample_eigvals[:k], k=k)
        n = len(sample_eigvals)
        lhs = (n - k) * l + sample_eigvals[:k].sum()
        rhs = sample_eigvals.sum()
        assert abs(lhs - rhs) < 1e-12

    def test_output_types(self, sample_eigvals):
        l, oe_hat = compute_oe_estimator(sample_eigvals, sample_eigvals[:3], k=3)
        assert isinstance(l, float)
        assert isinstance(oe_hat, np.ndarray)
        assert oe_hat.shape == (3,)

    def test_rank1_signal(self):
        """k=1 case should not raise."""
        rng = np.random.default_rng(5)
        Y = rng.standard_normal((100, 20))
        W = Y.T @ Y / (100 * 20)
        all_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        l, oe_hat = compute_oe_estimator(all_evals, all_evals[:1], k=1)
        assert oe_hat.shape == (1,)
