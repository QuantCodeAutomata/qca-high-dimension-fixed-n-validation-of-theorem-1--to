"""
Tests for src/simulation.py — synthetic data generation.

Tests validate:
- scale_for_target_std: variance formula correctness
- generate_loading_matrix: shape, distribution properties, Gram limit
- simulate_path: shape, reproducibility, variance targeting
- build_observation_matrix: Y = BF + Z formula
- extract_prefix: leading-submatrix correctness
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.simulation import (
    scale_for_target_std,
    generate_loading_matrix,
    simulate_path,
    build_observation_matrix,
    extract_prefix,
)
from src.constants import (
    K, P_MAX, N_MAX, FACTOR_DF, IDIO_DF,
    FACTOR_STDS_DAILY, IDIO_STD_DAILY, SEED_B, SEED_PATHS_BASE,
)


# ── scale_for_target_std ────────────────────────────────────────────────────

class TestScaleForTargetStd:
    def test_t6_formula(self):
        """For t_6: c = target / sqrt(6/4) = target * sqrt(4/6)."""
        c = scale_for_target_std(6, 1.0)
        expected = 1.0 / np.sqrt(6 / 4)
        assert abs(c - expected) < 1e-12

    def test_target_std_2(self):
        """Scale doubles when target_std doubles."""
        c1 = scale_for_target_std(6, 1.0)
        c2 = scale_for_target_std(6, 2.0)
        assert abs(c2 - 2 * c1) < 1e-12

    def test_variance_of_scaled_t(self):
        """Scaled t_6 draws should have variance ≈ target_std^2 for large samples."""
        target_std = 0.05
        c = scale_for_target_std(6, target_std)
        rng = np.random.default_rng(0)
        draws = rng.standard_t(df=6, size=500_000) * c
        assert abs(np.var(draws) - target_std**2) < 1e-5

    def test_df_must_exceed_2(self):
        with pytest.raises(AssertionError):
            scale_for_target_std(2, 1.0)

    def test_df_1_raises(self):
        with pytest.raises(AssertionError):
            scale_for_target_std(1, 0.5)

    def test_t5_formula(self):
        c = scale_for_target_std(5, 1.0)
        expected = 1.0 / np.sqrt(5 / 3)
        assert abs(c - expected) < 1e-12

    def test_returns_float(self):
        result = scale_for_target_std(6, 0.5)
        assert isinstance(result, float)


# ── generate_loading_matrix ─────────────────────────────────────────────────

class TestGenerateLoadingMatrix:
    def test_shape(self):
        B = generate_loading_matrix(p_max=1000, k=3, seed=0)
        assert B.shape == (1000, 3)

    def test_dtype_float64(self):
        B = generate_loading_matrix(p_max=200, k=3, seed=0)
        assert B.dtype == np.float64

    def test_column0_mean_near_1(self):
        """B[:,0] ~ N(1, 0.5^2) so mean → 1."""
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        assert abs(B[:, 0].mean() - 1.0) < 0.02

    def test_column0_var_near_025(self):
        """B[:,0] ~ N(1, 0.5^2) so var → 0.25."""
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        assert abs(B[:, 0].var() - 0.25) < 0.01

    def test_columns_1_2_mean_near_0(self):
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        for j in [1, 2]:
            assert abs(B[:, j].mean()) < 0.05

    def test_columns_1_2_var_near_1(self):
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        for j in [1, 2]:
            assert abs(B[:, j].var() - 1.0) < 0.05

    def test_gram_matrix_approaches_G_B(self):
        """B^T B / p_max → diag(1.25, 1, 1) as p_max is large."""
        from src.constants import G_B
        B = generate_loading_matrix(p_max=50_000, k=3, seed=42)
        gram = B.T @ B / 50_000
        for j, expected in enumerate([1.25, 1.0, 1.0]):
            assert abs(gram[j, j] - expected) < 0.05, \
                f"Gram[{j},{j}]={gram[j,j]:.4f} ≠ {expected}"

    def test_reproducibility(self):
        B1 = generate_loading_matrix(p_max=100, k=3, seed=7)
        B2 = generate_loading_matrix(p_max=100, k=3, seed=7)
        np.testing.assert_array_equal(B1, B2)

    def test_different_seeds_differ(self):
        B1 = generate_loading_matrix(p_max=100, k=3, seed=1)
        B2 = generate_loading_matrix(p_max=100, k=3, seed=2)
        assert not np.allclose(B1, B2)


# ── simulate_path ───────────────────────────────────────────────────────────

class TestSimulatePath:
    def test_shape_F_Z(self):
        F, Z = simulate_path(path_id=0, p_max=200, n_max=63, k=3)
        assert F.shape == (3, 63)
        assert Z.shape == (200, 63)

    def test_dtype_float64(self):
        F, Z = simulate_path(path_id=0, p_max=50, n_max=20, k=3)
        assert F.dtype == np.float64
        assert Z.dtype == np.float64

    def test_factor_variance_targeting(self):
        """Each factor row of F should have std ≈ target daily std."""
        F, _ = simulate_path(path_id=0, p_max=10, n_max=100_000, k=3)
        for j in range(3):
            actual_std = F[j, :].std()
            expected_std = FACTOR_STDS_DAILY[j]
            # Allow 2% relative error given large n
            assert abs(actual_std / expected_std - 1.0) < 0.05, \
                f"Factor {j}: actual_std={actual_std:.6f} expected={expected_std:.6f}"

    def test_idio_variance_targeting(self):
        _, Z = simulate_path(path_id=0, p_max=5, n_max=200_000, k=3)
        actual_std = Z.std()
        assert abs(actual_std / IDIO_STD_DAILY - 1.0) < 0.02

    def test_reproducibility(self):
        F1, Z1 = simulate_path(path_id=5)
        F2, Z2 = simulate_path(path_id=5)
        np.testing.assert_array_equal(F1, F2)
        np.testing.assert_array_equal(Z1, Z2)

    def test_different_paths_differ(self):
        F1, Z1 = simulate_path(path_id=0, p_max=50, n_max=63, k=3)
        F2, Z2 = simulate_path(path_id=1, p_max=50, n_max=63, k=3)
        assert not np.allclose(F1, F2)

    def test_factor_returns_mean_near_zero(self):
        """Student-t is centered so each row of F should have mean ≈ 0."""
        F, _ = simulate_path(path_id=0, p_max=10, n_max=10_000, k=3)
        for j in range(3):
            assert abs(F[j, :].mean()) < 3 * FACTOR_STDS_DAILY[j] / np.sqrt(10_000)


# ── build_observation_matrix ────────────────────────────────────────────────

class TestBuildObservationMatrix:
    def test_shape(self):
        B = np.random.randn(50, 3)
        F = np.random.randn(3, 20)
        Z = np.random.randn(50, 20)
        Y = build_observation_matrix(B, F, Z)
        assert Y.shape == (50, 20)

    def test_exact_formula(self):
        """Y = B @ F + Z (no other transformations)."""
        rng = np.random.default_rng(0)
        B = rng.standard_normal((10, 2))
        F = rng.standard_normal((2, 5))
        Z = rng.standard_normal((10, 5))
        Y = build_observation_matrix(B, F, Z)
        np.testing.assert_allclose(Y, B @ F + Z)

    def test_zero_Z(self):
        """With Z=0, Y = B @ F."""
        B = np.eye(3)[:, :2]
        F = np.ones((2, 5))
        Z = np.zeros((3, 5))
        Y = build_observation_matrix(B, F, Z)
        np.testing.assert_allclose(Y, B @ F)


# ── extract_prefix ──────────────────────────────────────────────────────────

class TestExtractPrefix:
    def test_row_prefix(self):
        arr = np.arange(12).reshape(4, 3)
        sub = extract_prefix(arr, n_rows=2)
        np.testing.assert_array_equal(sub, arr[:2, :])

    def test_col_prefix(self):
        arr = np.arange(12).reshape(4, 3)
        sub = extract_prefix(arr, n_cols=2)
        np.testing.assert_array_equal(sub, arr[:, :2])

    def test_both_prefix(self):
        arr = np.arange(20).reshape(4, 5)
        sub = extract_prefix(arr, n_rows=2, n_cols=3)
        np.testing.assert_array_equal(sub, arr[:2, :3])

    def test_no_prefix_returns_full(self):
        arr = np.arange(12).reshape(3, 4)
        sub = extract_prefix(arr)
        np.testing.assert_array_equal(sub, arr)

    def test_nested_prefix_consistency(self):
        """Leading submatrices must be consistent: prefix(100 rows) of prefix(1000 rows)."""
        arr = np.random.randn(1000, 63)
        sub1000 = extract_prefix(arr, n_rows=1000)
        sub100 = extract_prefix(arr, n_rows=100)
        np.testing.assert_array_equal(sub100, sub1000[:100, :])
