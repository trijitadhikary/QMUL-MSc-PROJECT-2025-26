"""Bootstrap-based per-edge confidence estimation for soft prior weighting.

Estimates the uncertainty of each directed edge by running a fast causal
discovery algorithm (PC) on bootstrap resamples.  The bootstrap frequency
of each directed edge becomes its *confidence* for the soft prior penalty:
high frequency → high confidence → stronger penalty if violated.

Usage::

    from src.models.bootstrap_confidence import estimate_bootstrap_confidences

    data_df = ...  # n_samples x n_nodes
    conf_mat = estimate_bootstrap_confidences(data_df, n_resamples=50, seed=7)
    # conf_mat[i, j] = fraction of bootstrap samples where edge i->j appeared
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.pc import run_pc
from src.generators.linear_gaussian import SyntheticDataset


def estimate_bootstrap_confidences(
    data: pd.DataFrame,
    n_resamples: int = 50,
    alpha: float = 0.05,
    seed: int = 7,
    verbose: bool = False,
) -> np.ndarray:
    """Estimate per-edge confidences via bootstrap + PC.

    For each bootstrap resample (drawn with replacement, same size as
    original), ``run_pc`` is invoked with Fisher's z-test at the given
    ``alpha``.  The directed-edges output of each run are tallied;
    ``conf_mat[i, j]`` = fraction of resamples where edge i → j appeared.

    Parameters
    ----------
    data:
        ``n_samples × n_nodes`` DataFrame of observations.
    n_resamples:
        Number of bootstrap resamples (default 50).
    alpha:
        Significance level for the PC conditional-independence test.
        Larger values → more edges detected → higher confidence values
        overall (default 0.05).
    seed:
        Random seed for reproducibility of resampling.
    verbose:
        If True, print progress every 10 resamples.

    Returns
    -------
    np.ndarray
        ``(n_nodes, n_nodes)`` float matrix where entry ``[i, j]`` is the
        fraction of bootstrap resamples that contained a directed edge
        from *j* → *i* (matching the codebase adjacency convention).
    """
    n = data.shape[1]
    rng = np.random.default_rng(seed)
    counts = np.zeros((n, n), dtype=float)

    for k in range(n_resamples):
        # Bootstrap resample (same size, with replacement)
        idx = rng.integers(0, len(data), size=len(data))
        boot_data = data.iloc[idx].reset_index(drop=True)

        ds = SyntheticDataset(data=boot_data, adjacency=None, node_names=list(data.columns))
        try:
            result = run_pc(ds, alpha=alpha, indep_test="fisherz")
            adj = result.adjacency  # adjacency convention: adj[i, j] = 1 means j -> i
            counts += adj
        except Exception:
            pass  # If PC fails on this resample, just skip it

        if verbose and (k + 1) % 10 == 0:
            print(f"  bootstrap {k + 1}/{n_resamples}")

    conf_mat = counts / n_resamples
    return conf_mat
