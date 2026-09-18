"""
Tests for src/error_metrics.py — finite-sample error decomposition.

Validates:
- compute_finite_errors: pathwise identity TE=OE+IE, range [0,1],
    special cases (perfect alignment, zero alignment, single factor)
- verify_decomposition: tolerance behavior
- compute_all_finite_errors: matches single-factor version elementwise
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.error_metrics import (
    compute_finite_errors,
    verify_decomposition,
    compute_all_finite_errors,
)


def _random_orthonormal(p: int, k: int, seed: int = 0) -> np.ndarray:
    """Return a random p x k matrix with orthonormal columns."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((p, k))
    Q, _ = np.linalg.qr(M)
    return Q[:, :k]


class TestComputeFiniteErrors:
    """Unit tests for compute_finite_errors (single factor)."""

    def test_perfect_alignment(self):
        """h_j = b_j => TE=0, OE=0, IE=0, RE=0."""
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        h_j = b[:, 0].copy()
        errs = compute_finite_errors(h_j, b, j=0)
        assert abs(errs["TE"]) < 1e-12
        assert abs(errs["OE"]) < 1e-12
        assert abs(errs["IE"]) < 1e-12
        assert abs(errs["RE"]) < 1e-12

    def test_perfect_alignment_factor1(self):
        """h_j = b_j for j=1 (second factor)."""
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        h_j = b[:, 1].copy()
        errs = compute_finite_errors(h_j, b, j=1)
        assert abs(errs["TE"]) < 1e-12

    def test_orthogonal_to_all_factors(self):
        """h_j orthogonal to all b_i => OE=1, TE=1."""
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        # Choose h orthogonal to entire subspace
        # Get k+1 vector in orthogonal complement
        Q_all, _ = np.linalg.qr(np.hstack([b, np.random.randn(p, p-k)]))
        h_j = Q_all[:, k]  # first vector orthogonal to b
        h_j = h_j / np.linalg.norm(h_j)
        errs = compute_finite_errors(h_j, b, j=0)
        assert abs(errs["OE"] - 1.0) < 1e-10
        assert abs(errs["TE"] - 1.0) < 1e-10

    def test_decomposition_identity(self):
        """TE = OE + IE pathwise for random h."""
        rng = np.random.default_rng(0)
        p, k = 200, 3
        b = _random_orthonormal(p, k)
        for _ in range(50):
            h_j = rng.standard_normal(p)
            h_j /= np.linalg.norm(h_j)
            errs = compute_finite_errors(h_j, b, j=0)
            assert abs(errs["TE"] - (errs["OE"] + errs["IE"])) < 1e-12, \
                f"TE={errs['TE']:.6f}, OE={errs['OE']:.6f}, IE={errs['IE']:.6f}"

    def test_values_in_unit_interval(self):
        """All error components should be in [0, 1]."""
        rng = np.random.default_rng(1)
        p, k = 150, 3
        b = _random_orthonormal(p, k)
        for _ in range(100):
            h = rng.standard_normal(p)
            h /= np.linalg.norm(h)
            errs = compute_finite_errors(h, b, j=1)
            for name, val in errs.items():
                assert 0 - 1e-12 <= val <= 1 + 1e-12, \
                    f"{name}={val} out of [0,1]"

    def test_h_in_subspace_oe_zero(self):
        """If h_j is exactly in span(b), then OE=0."""
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        rng = np.random.default_rng(3)
        coefs = rng.standard_normal(k)
        h = b @ coefs
        h /= np.linalg.norm(h)
        errs = compute_finite_errors(h, b, j=0)
        assert abs(errs["OE"]) < 1e-10

    def test_tolerance_clip(self):
        """proj_norm_sq slightly above 1 due to floating-point is clipped safely."""
        p, k = 50, 3
        b = _random_orthonormal(p, k)
        h_j = b[:, 0].copy()
        # Artificially perturb at machine epsilon scale
        h_j = h_j + 1e-16 * np.ones(p)
        h_j /= np.linalg.norm(h_j)
        errs = compute_finite_errors(h_j, b, j=0)
        assert 0 <= errs["TE"] <= 1 + 1e-10


class TestVerifyDecomposition:
    def test_exact_identity(self):
        assert verify_decomposition(0.5, 0.3, 0.2)

    def test_exact_zero(self):
        assert verify_decomposition(0.0, 0.0, 0.0)

    def test_tolerance_tight(self):
        assert verify_decomposition(0.5, 0.3, 0.2, tol=1e-12)

    def test_violation_detected(self):
        assert not verify_decomposition(0.5, 0.3, 0.1)

    def test_within_custom_tol(self):
        assert verify_decomposition(0.5, 0.3, 0.20001, tol=1e-3)

    def test_out_of_custom_tol(self):
        # Difference is 0.01 which clearly exceeds tol=1e-5
        assert not verify_decomposition(0.5, 0.3, 0.21, tol=1e-5)


class TestComputeAllFiniteErrors:
    """Vectorized multi-factor version should match single-factor version."""

    def test_matches_single_factor(self):
        """compute_all_finite_errors should match compute_finite_errors for each j."""
        rng = np.random.default_rng(42)
        p, k = 300, 3
        b = _random_orthonormal(p, k)
        h = _random_orthonormal(p, k, seed=7)

        bulk = compute_all_finite_errors(h, b, k)

        for j in range(k):
            single = compute_finite_errors(h[:, j], b, j)
            assert abs(bulk["TE"][j] - single["TE"]) < 1e-10, f"TE mismatch factor {j}"
            assert abs(bulk["OE"][j] - single["OE"]) < 1e-10, f"OE mismatch factor {j}"
            assert abs(bulk["IE"][j] - single["IE"]) < 1e-10, f"IE mismatch factor {j}"
            assert abs(bulk["RE"][j] - single["RE"]) < 1e-10, f"RE mismatch factor {j}"

    def test_shapes(self):
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        h = _random_orthonormal(p, k, seed=1)
        bulk = compute_all_finite_errors(h, b, k)
        for key in ["TE", "OE", "IE", "RE"]:
            assert bulk[key].shape == (k,)

    def test_decomposition_identity_vectorized(self):
        """TE = OE + IE for all factors simultaneously."""
        rng = np.random.default_rng(99)
        p, k = 500, 3
        b = _random_orthonormal(p, k)
        for _ in range(10):
            h = _random_orthonormal(p, k, seed=int(rng.integers(0, 1000)))
            bulk = compute_all_finite_errors(h, b, k)
            identity_err = np.abs(bulk["TE"] - (bulk["OE"] + bulk["IE"]))
            np.testing.assert_allclose(identity_err, 0, atol=1e-11)

    def test_all_values_in_unit_interval(self):
        p, k = 200, 3
        b = _random_orthonormal(p, k)
        h = _random_orthonormal(p, k, seed=5)
        bulk = compute_all_finite_errors(h, b, k)
        for key in ["TE", "OE", "IE", "RE"]:
            assert np.all(bulk[key] >= -1e-12), f"{key} has negative values"
            assert np.all(bulk[key] <= 1 + 1e-12), f"{key} exceeds 1"

    def test_perfect_alignment_all_factors(self):
        """When h = b (same eigenvectors), all errors should be 0."""
        p, k = 100, 3
        b = _random_orthonormal(p, k)
        bulk = compute_all_finite_errors(b, b, k)
        np.testing.assert_allclose(bulk["TE"], 0, atol=1e-12)
        np.testing.assert_allclose(bulk["OE"], 0, atol=1e-12)
        np.testing.assert_allclose(bulk["IE"], 0, atol=1e-12)

    def test_single_factor_k1(self):
        """k=1 case: should work correctly."""
        p = 100
        b = _random_orthonormal(p, 1)
        h = _random_orthonormal(p, 1, seed=11)
        bulk = compute_all_finite_errors(h, b, 1)
        assert bulk["TE"].shape == (1,)
        assert 0 <= bulk["TE"][0] <= 1 + 1e-12

    def test_extreme_case_h_orthogonal_to_b(self):
        """h orthogonal to span(b) => OE=1 for that factor."""
        p, k = 200, 3
        b = _random_orthonormal(p, k)
        rng = np.random.default_rng(0)
        # Build h by projecting random vectors out of span(b) then re-orthogonalizing
        vecs = []
        for _ in range(k):
            v = rng.standard_normal(p)
            v -= b @ (b.T @ v)          # remove the span(b) component
            v /= np.linalg.norm(v)
            vecs.append(v)
        h_orth = np.column_stack(vecs)   # columns are orthogonal to span(b)
        bulk = compute_all_finite_errors(h_orth, b, k)
        np.testing.assert_allclose(bulk["OE"], 1.0, atol=1e-10)
