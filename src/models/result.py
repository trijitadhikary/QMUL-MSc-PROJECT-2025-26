"""Shared result type for all causal discovery algorithm wrappers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AlgorithmResult:
	"""Unified result container returned by every algorithm wrapper.

	Attributes
	----------
	algorithm:
		Name of the algorithm that produced this result (e.g. ``"PC"``, ``"GES"``,
		``"NOTEARS"``).
	estimated_adjacency:
		Binary (0/1) directed adjacency matrix of shape (n, n).  Entry [i, j] = 1
		means the algorithm inferred a directed edge i → j.  Undirected edges
		in the CPDAG/PDAG output are represented symmetrically (both [i,j] and
		[j,i] set to 1).
	true_adjacency:
		Ground-truth binary adjacency matrix used for evaluation.
	data:
		The DataFrame that was passed to the algorithm.
	node_names:
		Ordered list of variable names corresponding to matrix rows/columns.
	"""
	algorithm: str
	estimated_adjacency: np.ndarray
	true_adjacency: np.ndarray
	data: pd.DataFrame
	node_names: list[str]


def causallearn_graph_to_adjacency(graph_matrix: np.ndarray) -> np.ndarray:
	"""Convert a causal-learn ``G.graph`` matrix to a binary adjacency matrix.

	causal-learn encodes edges as follows in its ``GeneralGraph.graph`` array:

	* ``graph[i, j] == 1``  and ``graph[j, i] == -1``  → directed edge i → j
	* ``graph[i, j] == 1``  and ``graph[j, i] == 1``   → undirected edge i — j
	* ``graph[i, j] == 0``  and ``graph[j, i] == 0``   → no edge

	The returned binary matrix sets entry [i, j] = 1 for directed i → j and
	also for undirected i — j (both directions set to 1 symmetrically).

	Parameters
	----------
	graph_matrix:
		The ``ndarray`` obtained from ``cg.G.graph`` or ``record["G"].graph``.

	Returns
	-------
	np.ndarray
		Binary (0/1) adjacency matrix of the same shape.
	"""
	g = np.asarray(graph_matrix)
	n = g.shape[0]
	adj = np.zeros((n, n), dtype=int)
	for i in range(n):
		for j in range(n):
			if i == j:
				continue
			if g[i, j] == 1 and g[j, i] == -1:
				# directed i → j
				adj[i, j] = 1
			elif g[i, j] == 1 and g[j, i] == 1:
				# undirected — represent symmetrically
				adj[i, j] = 1
	return adj
