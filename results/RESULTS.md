    # RESULTS — High-Dimension Fixed-n PCA Validation (Theorem 1/2/3)

    ## Overview

    This repository replicates five experiments from the paper's Section 8 and Appendix B.
    All data is synthetic (no market data). The three-factor US-equity-inspired calibration uses:
    - k=3 latent factors, n_fixed=63, p_max=50000, 1000 Monte Carlo paths
    - Factor returns: scaled t_6, annualized vols 0.16 / 0.08 / 0.06
    - Idiosyncratic: scaled t_5, annualized vol 0.40
    - Limiting Gram G_B = diag(1.25, 1.0, 1.0)

    **Decomposition identity check (Exp 1/2/3): TE=OE+IE max deviation = 1.11e-16**  
    **Decomposition identity check (Exp 4): TE=OE+IE max deviation = 1.11e-16**

    ---

    ## Experiment 1 — Vary-p Total Error Decomposition (Figure 1)

    Fixed n=63, p ∈ [100, 500, 5000, 10000, 20000, 50000].  
    Validates Theorem 1: finite total error sin²∠(h_j, b_j) → asymptotic TE_j as p grows.


**Factor 1**

| p | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 100 | 0.1077 | 0.0768 | 0.0085 | 0.0853 |
| 500 | 0.0880 | 0.0768 | 0.0085 | 0.0853 |
| 5000 | 0.0865 | 0.0768 | 0.0085 | 0.0853 |
| 10000 | 0.0858 | 0.0768 | 0.0085 | 0.0853 |
| 20000 | 0.0849 | 0.0768 | 0.0085 | 0.0853 |
| 50000 | 0.0853 | 0.0768 | 0.0085 | 0.0853 |

**Factor 2**

| p | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 100 | 0.4739 | 0.2915 | 0.0652 | 0.3567 |
| 500 | 0.4023 | 0.2915 | 0.0652 | 0.3567 |
| 5000 | 0.3642 | 0.2915 | 0.0652 | 0.3567 |
| 10000 | 0.3589 | 0.2915 | 0.0652 | 0.3567 |
| 20000 | 0.3553 | 0.2915 | 0.0652 | 0.3567 |
| 50000 | 0.3554 | 0.2915 | 0.0652 | 0.3567 |

**Factor 3**

| p | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 100 | 0.7346 | 0.4408 | 0.0542 | 0.4950 |
| 500 | 0.5684 | 0.4408 | 0.0542 | 0.4950 |
| 5000 | 0.5028 | 0.4408 | 0.0542 | 0.4950 |
| 10000 | 0.4973 | 0.4408 | 0.0542 | 0.4950 |
| 20000 | 0.4941 | 0.4408 | 0.0542 | 0.4950 |
| 50000 | 0.4934 | 0.4408 | 0.0542 | 0.4950 |

    **Key finding:** As p increases, finite TE converges toward asymptotic TE. 
    Out-of-subspace error (OE) dominates total predicted error in all factors.

    ![Figure 1](exp1_figure1.png)

    ---

    ## Experiment 2 — Rotation Error Convergence (Figure 2)

    Fixed n=63, p ∈ [100, 500, 5000, 10000, 20000, 50000].  
    Validates rotation component: finite RE_j → asymptotic RE_j as p grows.

    ### Mean rotation errors by p and factor

**Factor 1**

| p | finite_RE | asymp_RE |
|---|---|---|
| 100 | 0.0187 | 0.0092 |
| 500 | 0.0097 | 0.0092 |
| 5000 | 0.0093 | 0.0092 |
| 10000 | 0.0094 | 0.0092 |
| 20000 | 0.0093 | 0.0092 |
| 50000 | 0.0093 | 0.0092 |

**Factor 2**

| p | finite_RE | asymp_RE |
|---|---|---|
| 100 | 0.1858 | 0.0947 |
| 500 | 0.1242 | 0.0947 |
| 5000 | 0.1006 | 0.0947 |
| 10000 | 0.0969 | 0.0947 |
| 20000 | 0.0942 | 0.0947 |
| 50000 | 0.0949 | 0.0947 |

**Factor 3**

| p | finite_RE | asymp_RE |
|---|---|---|
| 100 | 0.2665 | 0.0917 |
| 500 | 0.1293 | 0.0917 |
| 5000 | 0.0978 | 0.0917 |
| 10000 | 0.0939 | 0.0917 |
| 20000 | 0.0912 | 0.0917 |
| 50000 | 0.0919 | 0.0917 |

**Key finding:** Rotation error persists at fixed n but converges to asymptotic limit as p grows.

![Figure 2](exp2_figure2.png)

---

## Experiment 3 — Observable Estimator l/θ_j for OE (Figure 3)

Fixed n=63, p ∈ [100, 500, 5000, 10000, 20000, 50000].  
Validates Theorem 2: l^(p)/θ_j^(p) → asymptotic OE_j as p grows.

### Mean OE comparison by p and factor

**Factor 1**

| p | finite_OE | OE_hat (l/θ) | asymp_OE |
|---|---|---|---|
| 100 | 0.0909 | 0.0772 | 0.0768 |
| 500 | 0.0791 | 0.0771 | 0.0768 |
| 5000 | 0.0779 | 0.0777 | 0.0768 |
| 10000 | 0.0772 | 0.0771 | 0.0768 |
| 20000 | 0.0764 | 0.0763 | 0.0768 |
| 50000 | 0.0768 | 0.0767 | 0.0768 |

**Factor 2**

| p | finite_OE | OE_hat (l/θ) | asymp_OE |
|---|---|---|---|
| 100 | 0.3689 | 0.2079 | 0.2915 |
| 500 | 0.3216 | 0.2823 | 0.2915 |
| 5000 | 0.2953 | 0.2918 | 0.2915 |
| 10000 | 0.2922 | 0.2904 | 0.2915 |
| 20000 | 0.2902 | 0.2893 | 0.2915 |
| 50000 | 0.2898 | 0.2894 | 0.2915 |

**Factor 3**

| p | finite_OE | OE_hat (l/θ) | asymp_OE |
|---|---|---|---|
| 100 | 0.6383 | 0.2724 | 0.4408 |
| 500 | 0.5003 | 0.4003 | 0.4408 |
| 5000 | 0.4454 | 0.4362 | 0.4408 |
| 10000 | 0.4418 | 0.4372 | 0.4408 |
| 20000 | 0.4400 | 0.4377 | 0.4408 |
| 50000 | 0.4389 | 0.4380 | 0.4408 |

    **Key finding:** Observable estimator l/θ_j approaches asymptotic OE as p grows,
    and typically lies below finite OE (conservative lower bound).

    ![Figure 3](exp3_figure3.png)

    ---

    ## Experiment 4 — Fixed-p Sensitivity to n (Figure 4, Table 2)

    Fixed p=3000, n ∈ [20, 30, 45, 60, 63, 90, 120, 180, 250].  
    Validates that total error decreases with n and that OE dominates predicted error.


**Factor 1**

| n | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 20 | 0.2498 | 0.2178 | 0.0275 | 0.2453 |
| 30 | 0.1767 | 0.1546 | 0.0186 | 0.1732 |
| 45 | 0.1190 | 0.1056 | 0.0113 | 0.1168 |
| 60 | 0.0903 | 0.0805 | 0.0081 | 0.0886 |
| 63 | 0.0860 | 0.0768 | 0.0075 | 0.0843 |
| 90 | 0.0611 | 0.0544 | 0.0055 | 0.0599 |
| 120 | 0.0459 | 0.0411 | 0.0040 | 0.0451 |
| 180 | 0.0307 | 0.0276 | 0.0025 | 0.0301 |
| 250 | 0.0222 | 0.0199 | 0.0019 | 0.0218 |

**Factor 2**

| n | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 20 | 0.6814 | 0.5654 | 0.1062 | 0.6715 |
| 30 | 0.5714 | 0.4632 | 0.0953 | 0.5584 |
| 45 | 0.4616 | 0.3641 | 0.0856 | 0.4497 |
| 60 | 0.3886 | 0.3013 | 0.0754 | 0.3767 |
| 63 | 0.3754 | 0.2910 | 0.0724 | 0.3634 |
| 90 | 0.2931 | 0.2227 | 0.0614 | 0.2841 |
| 120 | 0.2315 | 0.1763 | 0.0460 | 0.2223 |
| 180 | 0.1576 | 0.1234 | 0.0281 | 0.1515 |
| 250 | 0.1149 | 0.0919 | 0.0186 | 0.1105 |

**Factor 3**

| n | finite_TE | asymp_OE | asymp_IE | asymp_TE |
|---|---|---|---|---|
| 20 | 0.8276 | 0.7467 | 0.0645 | 0.8113 |
| 30 | 0.7261 | 0.6439 | 0.0664 | 0.7104 |
| 45 | 0.6121 | 0.5319 | 0.0674 | 0.5993 |
| 60 | 0.5271 | 0.4524 | 0.0630 | 0.5154 |
| 63 | 0.5106 | 0.4382 | 0.0610 | 0.4992 |
| 90 | 0.4079 | 0.3464 | 0.0539 | 0.4003 |
| 120 | 0.3308 | 0.2818 | 0.0411 | 0.3230 |
| 180 | 0.2339 | 0.2037 | 0.0256 | 0.2293 |
| 250 | 0.1741 | 0.1537 | 0.0171 | 0.1708 |

    ### Table 2 — Out-of-subspace share of predicted error (%)
    share_j(n) = 100 × mean(OE_j) / mean(TE_j)

    | Factor | 20 | 30 | 45 | 60 | 63 | 90 | 120 | 180 | 250 |
| Factor 1 | 88.8 | 89.3 | 90.3 | 90.9 | 91.1 | 90.8 | 91.1 | 91.6 | 91.5 |
| Factor 2 | 84.2 | 82.9 | 81.0 | 80.0 | 80.1 | 78.4 | 79.3 | 81.4 | 83.2 |
| Factor 3 | 92.0 | 90.6 | 88.8 | 87.8 | 87.8 | 86.5 | 87.3 | 88.8 | 90.0 |

**Key finding:** OE constitutes ~80-93% of predicted total error across all n and factors,
confirming out-of-subspace dominance. Errors remain economically meaningful even at n=250.

![Figure 4](exp4_figure4.png)
![Table 2](exp4_table2_heatmap.png)

---

## Experiment 5 — Non-estimability of Rotation Error (Theorem 3)

Single realized path (n=63, p=3000). Orbit of 5000 admissible Σ_f matrices.  
Validates Theorem 3: OE is fixed while RE varies broadly across the orbit.

### Rotation error range across admissible orbit

- **Factor 1**: OE = 0.1088 (invariant), RE ∈ [0.0002, 1.0000]
- **Factor 2**: OE = 0.3071 (invariant), RE ∈ [0.0001, 1.0000]
- **Factor 3**: OE = 0.4723 (invariant), RE ∈ [0.0002, 1.0000]

**Key finding:** Rotation error RE spans a broad interval [0, ~1] while OE remains 
exactly constant. This demonstrates that IE is non-identifiable from data alone when k≥2.

![Figure 5](exp5_figure5.png)

---

## Files

| File | Description |
|------|-------------|
| `exp1_figure1.png` | Exp 1: Mean total error decomposition vs p |
| `exp2_figure2.png` | Exp 2: Mean rotation error vs p |
| `exp3_figure3.png` | Exp 3: Observable estimator vs p |
| `exp4_figure4.png` | Exp 4: Mean total error vs n |
| `exp4_table2_heatmap.png` | Exp 4: Table 2 OE share heatmap |
| `exp5_figure5.png` | Exp 5: Non-estimability illustration |
| `exp123_results.parquet` | Raw MC results for exp 1/2/3 |
| `exp4_results.parquet` | Raw MC results for exp 4 |
| `exp4_table2.csv` | Table 2 data |
| `exp5_results.parquet` | Orbit results for exp 5 |
