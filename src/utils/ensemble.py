"""Ensemble consensus functions for combining multiple causal discovery results.

Combines adjacency matrices from multiple algorithms into a single consensus
estimate.  Supported strategies:

* ``"majority"`` (default) — an edge is kept if at least half of the
  algorithms include it (``ceil(n_algorithms / 2)``).
* ``"intersection"`` — an edge is kept only if **all** algorithms include it.
* ``"union"`` — an edge is kept if **any** algorithm includes it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.models.result import AlgorithmResult

ConsensusStrategy = Literal["majority", "intersection", "union"]


def ensemble_consensus(
    results: list[AlgorithmResult],
    strategy: ConsensusStrategy = "majority",
) -> AlgorithmResult:
    """Combine several algorithm outputs into a single consensus graph.

    Parameters
    ----------
    results:
        List of ``AlgorithmResult`` objects from different algorithms or
        different runs.  All must have the same shape adjacency matrices.
    strategy:
        Consensus rule:

        * ``"majority"`` — edge present in ≥ half of the inputs.
        * ``"intersection"`` — edge present in all inputs.
        * ``"union"`` — edge present in any input.

    Returns
    -------
    AlgorithmResult
        A new result whose ``estimated_adjacency`` is the consensus matrix.
        The ``algorithm`` field is set to
        ``"Ensemble(majority)"`` / ``"(intersection)"`` / ``"(union)"``.
        The ``true_adjacency`` and ``data`` are taken from the first result.
    """
    if not results:
        raise ValueError("At least one result is required.")

    n_algorithms = len(results)
    shape = results[0].estimated_adjacency.shape
    for r in results:
        if r.estimated_adjacency.shape != shape:
            raise ValueError("All results must have the same adjacency shape.")

    # Stack adjacency matrices → (n_algorithms, n_nodes, n_nodes)
    stack = np.stack([r.estimated_adjacency for r in results], axis=0)

    if strategy == "majority":
        threshold = (n_algorithms + 1) // 2  # ceil(n / 2)
        consensus = (stack.sum(axis=0) >= threshold).astype(int)
    elif strategy == "intersection":
        consensus = (stack.sum(axis=0) == n_algorithms).astype(int)
    elif strategy == "union":
        consensus = (stack.sum(axis=0) > 0).astype(int)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    return AlgorithmResult(
        algorithm=f"Ensemble({strategy})",
        estimated_adjacency=consensus,
        true_adjacency=results[0].true_adjacency,
        data=results[0].data,
        node_names=results[0].node_names,
    )
