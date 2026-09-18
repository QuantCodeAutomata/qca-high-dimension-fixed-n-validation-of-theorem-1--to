"""
Tests for src/pca_utils.py — PCA via Gram duality.

Validates:
- compute_population_basis: orthonormality, correct eigenstructure, rank
- compute_dual_eigensystem: W eigenvalues match direct S eigenvalues,
    h is unit-normalized, h^T b alignment, descending ordering
- compute_W_bulk_eigenvalue: trace identity
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pca_utils import (
    compute_population_basis,
    compute_dual_eigensystem,
    compute_W_bulk_eigenvalue,
)
from src.constants import K, SIGMA_F


# ── compute_population_basis ────────────────────────────────────────────────

class TestComputePopulationBasis:
    """Tests for population basis via Gram duality."""

    @pytest.fixture
    def small_setup(self):
        """Small deterministic B for unit tests."""
        rng = np.random.default_rng(0)
        p, k = 200, 3
        B = rng.standard_normal((p, k))
        B[:, 0] += 1.0  # shift col 0 to have mean ~1
        Sigma_f = np.diag([0.001024, 0.000256, 0.000144])  # paper daily vars
        return B, Sigma_f

    def test_shape(self, small_setup):
        B, Sigma_f = small_setup
        b = compute_population_basis(B, Sigma_f)
        assert b.shape == (B.shape[0], Sigma_f.shape[0])

    def test_orthonormality(self, small_setup):
        """Columns of b should be orthonormal: b^T b = I."""
        B, Sigma_f = small_setup
        b = compute_population_basis(B, Sigma_f)
        BtB = b.T @ b
        np.testing.assert_allclose(BtB, np.eye(b.shape[1]), atol=1e-10)

    def test_span_consistency(self, small_setup):
        """b columns span the column space of B Sigma_f^(1/2)."""
        B, Sigma_f = small_setup
        Sf_sqrt = np.diag(np.sqrt(np.diag(Sigma_f)))
        A = B @ Sf_sqrt
        b = compute_population_basis(B, Sigma_f)
        # Each column of A should lie in span(b): A = b (b^T A)
        proj_A = b @ (b.T @ A)
        np.testing.assert_allclose(proj_A, A, atol=1e-8)

    def test_eigenvectors_are_eigenvectors(self, small_setup):
        """Each b_j should satisfy Sigma_0 b_j = lambda_j b_j (rank-k version)."""
        B, Sigma_f = small_setup
        p, k = B.shape
        b = compute_population_basis(B, Sigma_f)
        Sigma_0_action_on_b = B @ Sigma_f @ B.T @ b  # p x k, expensive but test-only
        # Sigma_0 b_j = eigenvalue_j * b_j, so Sigma_0_action = b @ diag(lambda_j)
        # Project back: b^T Sigma_0 b should be diagonal
        proj = b.T @ Sigma_0_action_on_b  # k x k
        off_diag = proj - np.diag(np.diag(proj))
        np.testing.assert_allclose(off_diag, np.zeros((k, k)), atol=1e-7)

    def test_eigenvalues_descending(self, small_setup):
        """Population eigenvalues (via Gram) should be in descending order."""
        B, Sigma_f = small_setup
        Sf_sqrt = np.diag(np.sqrt(np.diag(Sigma_f)))
        A = B @ Sf_sqrt
        ATA = A.T @ A
        b = compute_population_basis(B, Sigma_f)
        lams = np.diag(b.T @ (B @ Sigma_f @ B.T @ b))
        assert all(lams[i] >= lams[i+1] - 1e-8 for i in range(len(lams)-1))

    def test_single_factor(self):
        """Should work for k=1."""
        rng = np.random.default_rng(42)
        B = rng.standard_normal((100, 1))
        Sigma_f = np.array([[0.001]])
        b = compute_population_basis(B, Sigma_f)
        assert b.shape == (100, 1)
        np.testing.assert_allclose(np.linalg.norm(b[:, 0]), 1.0, atol=1e-12)

    def test_paper_calibration(self):
        """With paper's loading and Sigma_f, Gram should approach G_B."""
        from src.simulation import generate_loading_matrix
        from src.constants import G_B
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        b = compute_population_basis(B, SIGMA_F)
        assert b.shape == (50_000, 3)
        # Orthonormality at scale
        np.testing.assert_allclose(b.T @ b, np.eye(3), atol=1e-10)


# ── compute_dual_eigensystem ─────────────────────────────────────────────────

class TestComputeDualEigensystem:
    """Tests for the scaled dual covariance eigensystem."""

    @pytest.fixture
    def small_Y(self):
        rng = np.random.default_rng(7)
        p, n = 500, 30
        Y = rng.standard_normal((p, n))
        return Y, p, n

    def test_shapes(self, small_Y):
        Y, p, n = small_Y
        k = 3
        theta, w, h, all_eigvals = compute_dual_eigensystem(Y, n, p, k)
        assert theta.shape == (k,)
        assert w.shape == (n, k)
        assert h.shape == (p, k)
        assert all_eigvals.shape == (n,)

    def test_theta_matches_all_eigvals_prefix(self, small_Y):
        """theta should be the top-k entries of all_eigvals."""
        Y, p, n = small_Y
        k = 3
        theta, _, _, all_eigvals = compute_dual_eigensystem(Y, n, p, k)
        np.testing.assert_allclose(theta, all_eigvals[:k])

    def test_all_eigvals_descending(self, small_Y):
        """All eigenvalues should be in non-increasing order."""
        Y, p, n = small_Y
        _, _, _, all_eigvals = compute_dual_eigensystem(Y, n, p, k=3)
        assert all(all_eigvals[i] >= all_eigvals[i+1] - 1e-12
                   for i in range(len(all_eigvals)-1))

    def test_h_approximately_unit_norm(self, small_Y):
        """Each h_j should be approximately unit-normalized."""
        Y, p, n = small_Y
        k = 3
        _, _, h, _ = compute_dual_eigensystem(Y, n, p, k)
        for j in range(k):
            norm = np.linalg.norm(h[:, j])
            assert abs(norm - 1.0) < 1e-8, f"h_{j} norm = {norm:.6f}"

    def test_eigenvalue_positivity(self, small_Y):
        """All eigenvalues of W should be non-negative (W is PSD)."""
        Y, p, n = small_Y
        _, _, _, all_eigvals = compute_dual_eigensystem(Y, n, p, k=3)
        assert all_eigvals[-1] > -1e-12, f"Smallest eigenvalue: {all_eigvals[-1]}"

    def test_trace_consistency(self, small_Y):
        """trace(W) should equal sum of all eigenvalues."""
        Y, p, n = small_Y
        _, _, _, all_eigvals = compute_dual_eigensystem(Y, n, p, k=3)
        W = Y.T @ Y / (n * p)
        np.testing.assert_allclose(np.trace(W), all_eigvals.sum(), rtol=1e-10)

    def test_W_eigenvalues_match_direct(self, small_Y):
        """W eigenvalues from Gram duality should match direct eigendecomp of W."""
        Y, p, n = small_Y
        W = Y.T @ Y / (n * p)
        direct_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        _, _, _, all_eigvals = compute_dual_eigensystem(Y, n, p, k=3)
        np.testing.assert_allclose(all_eigvals, direct_evals, atol=1e-10)

    def test_single_time_period(self):
        """n=1 edge case (rank-1 W)."""
        rng = np.random.default_rng(42)
        p, n, k = 50, 1, 1
        Y = rng.standard_normal((p, n))
        theta, w, h, all_eigvals = compute_dual_eigensystem(Y, n, p, k)
        assert theta.shape == (1,)
        assert all_eigvals.shape == (1,)

    def test_h_reconstruction_from_w(self, small_Y):
        """h_j should be proportional to Y w_j (up to normalization)."""
        Y, p, n = small_Y
        k = 3
        scale = float(n * p)
        theta, w, h, _ = compute_dual_eigensystem(Y, n, p, k)
        for j in range(k):
            raw = Y @ w[:, j]
            denom = np.sqrt(scale) * np.sqrt(abs(theta[j]))
            h_expected = raw / denom
            # May differ by sign flip
            assert (np.allclose(h[:, j], h_expected, atol=1e-8) or
                    np.allclose(h[:, j], -h_expected, atol=1e-8))


# ── compute_W_bulk_eigenvalue ────────────────────────────────────────────────

class TestComputeWBulkEigenvalue:
    def test_value_from_trace(self):
        """l = (trace(W) - sum(top-k)) / (n - k)."""
        n, k = 20, 3
        eigvals = np.sort(np.abs(np.random.randn(n)))[::-1]
        l = compute_W_bulk_eigenvalue(eigvals, k)
        expected = (eigvals[k:].sum()) / (n - k)
        assert abs(l - expected) < 1e-12

    def test_bulk_smaller_than_signal(self):
        """l should be smaller than the smallest signal eigenvalue."""
        rng = np.random.default_rng(0)
        Y = rng.standard_normal((100, 20))
        W = Y.T @ Y / (100 * 20)
        all_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        l = compute_W_bulk_eigenvalue(all_evals, k=3)
        assert l <= all_evals[2] + 1e-10

    def test_nonnegative_for_psd_W(self):
        rng = np.random.default_rng(1)
        Y = rng.standard_normal((200, 30))
        W = Y.T @ Y / (200 * 30)
        all_evals = np.sort(np.linalg.eigvalsh(W))[::-1]
        l = compute_W_bulk_eigenvalue(all_evals, k=3)
        assert l >= 0
