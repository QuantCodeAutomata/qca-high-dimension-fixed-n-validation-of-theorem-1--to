"""
generate_data.py
================
Generates and caches the global loading matrix B used across all experiments.

All data in this project is fully synthetic — no market data is downloaded.
This script provides a convenient entry point to pre-generate and inspect
the shared B matrix before running experiments.

Usage
-----
    python data/generate_data.py
"""
import sys
from pathlib import Path

# Allow imports from parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.constants import K, P_MAX, SEED_B
from src.simulation import generate_loading_matrix


def main() -> None:
    """Generate and report the global loading matrix B."""
    print(f"Generating loading matrix B  (p_max={P_MAX}, k={K}, seed={SEED_B}) …")
    B = generate_loading_matrix(p_max=P_MAX, k=K, seed=SEED_B)
    print(f"  Shape   : {B.shape}")
    print(f"  dtype   : {B.dtype}")
    print(f"  B[:,0]  mean={B[:, 0].mean():.4f}  var={B[:, 0].var():.4f}")
    print(f"  B[:,1:] mean={B[:, 1:].mean():.4f}  var={B[:, 1:].var():.4f}")

    gram = B.T @ B / P_MAX
    print(f"  Empirical Gram B^T B / p_max ≈ diag{np.diag(gram).round(4).tolist()}")
    print(
        "  (limiting value is diag[1.25, 1.0, 1.0] — approaches this as p_max→∞)"
    )
    print("\nNo files written.  Experiments regenerate B on-the-fly with the same seed.")


if __name__ == "__main__":
    main()
