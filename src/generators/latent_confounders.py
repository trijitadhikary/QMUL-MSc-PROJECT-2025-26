"""Data generator with latent confounders.

Generates observations from a DAG where some nodes are unobserved (latent),
creating hidden confounding.  The returned ground-truth adjacency contains
only edges among observed variables, so structural metrics measure how well
algorithms recover the causal structure despite the confounders.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.generators.linear_gaussian import SyntheticDataset


def generate_latent_confounder_data(
    n_samples: int = 500,
    n_observed: int = 5,
    n_latent: int = 2,
    obs_edge_prob: float = 0.3,
    latent_edge_prob: float = 0.4,
    noise_scale: float = 1.0,
    weight_low: float = 0.5,
    weight_high: float = 2.0,
    seed: int = 7,
) -> SyntheticDataset:
    r"""Generate observations with latent confounders.

    The generative process:

    1. Build an observed-only DAG (``n_observed`` nodes, Erdős–Rényi).
    2. Add ``n_latent`` pure-confounding root nodes, each connected to
       a random subset of observed nodes (``latent_edge_prob`` each;
       at least 2 to ensure genuine confounding).
    3. Sample linear-Gaussian edge weights and generate data from the
       *full* DAG (latent + observed).
    4. Return a ``SyntheticDataset`` containing **only the observed
       columns**; ``.adjacency`` is the observed-subgraph adjacency, so
       metrics are computed against the recoverable causal structure.

    The adjacency convention follows
    :func:`~src.generators.linear_gaussian._sample_weights_and_data`:
    ``adj[i, j] = 1`` means there is an edge from node *j* → node *i*.
    All edges are lower-triangular (topological order).

    Parameters
    ----------
    n_samples:
        Number of i.i.d. observations.
    n_observed:
        Number of observed (visible) variables.
    n_latent:
        Number of latent (hidden) confounders.
    obs_edge_prob:
        Edge probability for the observed-only DAG.
    latent_edge_prob:
        For each latent node, probability of an edge to each observed
        node (clamped to ≥2 edges per latent).
    noise_scale:
        Standard deviation of additive Gaussian noise.
    weight_low, weight_high:
        Bounds for uniformly-sampled absolute edge weights (signs
        randomised independently).
    seed:
        Random seed for full reproducibility.

    Returns
    -------
    SyntheticDataset
        Observed data (``n_samples × n_observed``), observed-subgraph
        adjacency (``n_observed × n_observed``), and node names.
    """
    if n_observed <= 1:
        raise ValueError("n_observed must be > 1")
    if n_latent < 0:
        raise ValueError("n_latent must be >= 0")
    if n_latent == 0:
        raise ValueError("n_latent must be > 0 for confounded data; "
                         "use generate_linear_gaussian_dag_data otherwise")
    if latent_edge_prob <= 0 or latent_edge_prob > 1:
        raise ValueError("latent_edge_prob must be in (0, 1]")

    rng = np.random.default_rng(seed)
    n_total = n_observed + n_latent

    # Topological order: latents first (0..n_latent-1), then observed
    # so adj[i, j] = 1 (j → i) is only allowed when i > j.
    # ------------------------------------------------------------------
    # Full adjacency (n_total × n_total), lower-triangular.
    adj_full = np.zeros((n_total, n_total), dtype=int)

    # ---- observed-observed edges (Erdős–Rényi) ---------------------
    obs_start = n_latent
    for i in range(obs_start, n_total):
        for j in range(obs_start, i):  # j < i, lower-triangular
            if rng.random() < obs_edge_prob:
                adj_full[i, j] = 1  # j → i (observed → observed)

    # ---- latent → observed edges (confounding) --------------------
    for latent_idx in range(n_latent):
        # Determine which observed nodes this latent confounds.
        candidates = list(range(obs_start, n_total))
        rng.shuffle(candidates)
        # Choose at least 2 edges per latent (or all if fewer observed).
        n_edges = max(2, round(latent_edge_prob * n_observed))
        n_edges = min(n_edges, n_observed)
        for obs_idx in candidates[:n_edges]:
            adj_full[obs_idx, latent_idx] = 1  # latent_idx → obs_idx

    # ---- generate data from the full DAG --------------------------
    data_full = _generate_from_adjacency(
        adj_full, n_samples, weight_low, weight_high, noise_scale, rng,
    )

    # ---- keep only observed columns -------------------------------
    observed_cols = list(range(obs_start, n_total))
    data_obs = data_full.iloc[:, observed_cols].copy()
    data_obs.columns = [f"X{i}" for i in range(n_observed)]

    # ---- ground-truth adjacency: observed-subgraph only -----------
    adj_obs = adj_full[obs_start:, obs_start:].copy()

    return SyntheticDataset(
        data=data_obs,
        adjacency=adj_obs,
        node_names=[f"X{i}" for i in range(n_observed)],
    )


def _generate_from_adjacency(
    adjacency: np.ndarray,
    n_samples: int,
    weight_low: float,
    weight_high: float,
    noise_scale: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Linear-Gaussian SEM from a given binary adjacency matrix.

    Follows the same convention as
    :func:`~src.generators.linear_gaussian._sample_weights_and_data`:
    ``adj[i, j] = 1`` means j → i.
    """
    n_nodes = adjacency.shape[0]
    weights = rng.uniform(weight_low, weight_high, size=(n_nodes, n_nodes))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_nodes, n_nodes))
    weighted_adj = adjacency * weights * signs

    data = np.zeros((n_samples, n_nodes), dtype=float)
    for node_idx in range(n_nodes):
        parent_cols = np.where(adjacency[node_idx] == 1)[0]
        noise = rng.normal(loc=0.0, scale=noise_scale, size=n_samples)
        if parent_cols.size == 0:
            data[:, node_idx] = noise
        else:
            parent_vals = data[:, parent_cols]
            parent_w = weighted_adj[node_idx, parent_cols]
            data[:, node_idx] = parent_vals @ parent_w + noise

    node_names = [f"V{i}" for i in range(n_nodes)]
    return pd.DataFrame(data, columns=node_names)
