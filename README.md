# High-Dimension Fixed-n PCA Validation (Theorems 1, 2, 3)

Replication of the paper's Section 8 and Appendix B Monte Carlo experiments for
principal-direction estimation error in high-dimensional factor models.

## Overview

Five experiments validate pathwise asymptotic limits for PCA in high-dimension,
low-sample-size (HDLSS) regimes using a US-equity-inspired three-factor calibration:

| Parameter | Value |
|---|---|
| Latent factors k | 3 |
| Fixed sample size n | 63 (trading days ≈ quarter) |
| Max dimension p_max | 50 000 |
| Monte Carlo paths | 1 000 |
| Factor distribution | scaled t₆, ann. vols 0.16 / 0.08 / 0.06 |
| Idiosyncratic distribution | scaled t₅, ann. vol 0.40 |
| Limiting loading Gram G_B | diag(1.25, 1.0, 1.0) |

## Experiment descriptions

| ID | Title | Key validation |
|---|---|---|
| Exp 1 | Vary-p total error decomposition | TE_finite → TE_asymptotic as p↑ (Fig. 1) |
| Exp 2 | Rotation error convergence | RE_finite → RE_asymptotic as p↑ (Fig. 2) |
| Exp 3 | Observable OE estimator | l/θⱼ → OE_j as p↑ (Fig. 3) |
| Exp 4 | Vary-n sensitivity at fixed p=3000 | error vs. sample length (Fig. 4, Table 2) |
| Exp 5 | Non-estimability of rotation error | OE constant, RE spans [0,1] (Theorem 3) |

## Repository structure

```
.
├── data/               # Data generation utilities (all synthetic — no market data)
├── src/                # Core modules
│   ├── constants.py    # Simulation parameters
│   ├── simulation.py   # B, F, Z generation (Student-t)
│   ├── pca_utils.py    # Gram duality PCA, dual covariance
│   ├── error_metrics.py# TE / OE / IE / RE decomposition
│   ├── asymptotic.py   # Asymptotic OE, IE, TE, RE targets
│   └── visualization.py# Figure 1-5 style plots
├── exp/                # Experiment runners
│   ├── run_all.py      # Master script — runs all 5 experiments
│   ├── run_exp123.py   # Exp 1/2/3 (vary-p Monte Carlo)
│   ├── run_exp4.py     # Exp 4 (vary-n at fixed p)
│   └── run_exp5.py     # Exp 5 (non-estimability orbit)
├── tests/              # pytest test suite (110 tests)
├── results/            # Output plots, tables, and RESULTS.md
└── README.md
```

## Running the experiments

```bash
# Install dependencies (if needed)
pip install numpy scipy pandas matplotlib seaborn joblib pyarrow

# Run all five experiments (~2 minutes on 2 cores)
python exp/run_all.py

# Or run individually
python exp/run_exp123.py   # Experiments 1, 2, 3
python exp/run_exp4.py     # Experiment 4
python exp/run_exp5.py     # Experiment 5
```

## Running tests

```bash
python -m pytest tests/ -v
```

All 110 tests should pass in ~30 seconds.

## Results

See [`results/RESULTS.md`](results/RESULTS.md) for full numeric tables and figure references.

Key findings:
- **Finite → asymptotic convergence**: mean total error (TE) converges to asymptotic
  TE as p grows at fixed n=63, confirming Theorem 1 pathwise.
- **OE dominance**: out-of-subspace error accounts for ~90% of predicted total error
  across all three factors and sample sizes.
- **Non-identifiability**: asymptotic rotation error (RE) spans the full [0, 1]
  interval while OE, observable eigenvalues, and sample PCs remain exactly unchanged,
  confirming Theorem 3 (Appendix B).

## Notes

- All data is **fully synthetic** — no market data is used or required.
- The global loading matrix B is drawn once and reused across all paths and p-values
  to ensure nested-prefix consistency.
- Reproducibility: set `NUMPY_SEED` environment variable or see seeds in `src/constants.py`.
