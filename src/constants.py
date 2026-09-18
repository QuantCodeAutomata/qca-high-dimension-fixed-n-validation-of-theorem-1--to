"""
Global simulation constants following the paper's Section 8 calibration.

US-equity-inspired three-factor model:
  - k=3 latent factors
  - Factor df=6 Student-t, annualized vols 0.16, 0.08, 0.06
  - Idiosyncratic df=5 Student-t, annualized vol 0.40
  - Limiting loading Gram G_B = diag(1.25, 1.0, 1.0)
"""

import numpy as np

# Model dimensions
K: int = 3                  # number of latent factors
P_MAX: int = 50_000         # maximum cross-sectional dimension
N_MAX: int = 250            # maximum time-series length

# Experiment grids
N_FIXED: int = 63           # fixed n for exp 1/2/3
P_FIXED: int = 3_000        # fixed p for exp 4
PATHS: int = 1_000          # Monte Carlo replications
P_GRID: list = [100, 500, 5_000, 10_000, 20_000, 50_000]   # for exp 1/2/3
N_GRID: list = [20, 30, 45, 60, 63, 90, 120, 180, 250]     # for exp 4

# Student-t calibration
FACTOR_DF: int = 6          # degrees of freedom for factor t-distribution
IDIO_DF: int = 5            # degrees of freedom for idiosyncratic t-distribution

# Annualized volatilities (paper calibration)
FACTOR_VOLS_ANNUAL: np.ndarray = np.array([0.16, 0.08, 0.06])
IDIO_VOL_ANNUAL: float = 0.40
TRADING_DAYS: int = 250     # annualization convention

# Derived daily standard deviations
FACTOR_STDS_DAILY: np.ndarray = FACTOR_VOLS_ANNUAL / np.sqrt(TRADING_DAYS)
IDIO_STD_DAILY: float = IDIO_VOL_ANNUAL / np.sqrt(TRADING_DAYS)

# Daily variances
FACTOR_VARS_DAILY: np.ndarray = FACTOR_STDS_DAILY ** 2
IDIO_VAR_DAILY: float = IDIO_STD_DAILY ** 2   # delta^2 in the paper

# Factor covariance matrix Sigma_f (diagonal)
SIGMA_F: np.ndarray = np.diag(FACTOR_VARS_DAILY)

# Limiting loading Gram matrix G_B = diag(1.25, 1, 1)
# E[b1^2] = Var[b1] + E[b1]^2 = 0.25 + 1.0^2 = 1.25
# E[b2^2] = Var[b2] = 1.0 (mean=0)
# E[b3^2] = Var[b3] = 1.0 (mean=0)
G_B: np.ndarray = np.diag([1.25, 1.0, 1.0])

# Random seeds for reproducibility
SEED_B: int = 42            # seed for loading matrix B
SEED_PATHS_BASE: int = 1000  # base seed; path r uses seed SEED_PATHS_BASE + r
