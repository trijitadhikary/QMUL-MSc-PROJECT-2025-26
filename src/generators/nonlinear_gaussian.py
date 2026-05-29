"""Nonlinear SEM data generators with additive Gaussian noise."""

from __future__ import annotations

from typing import Callable, Literal

import networkx as nx
import numpy as np

from src.generators.linear_gaussian import (
	SyntheticDataset,
	_strictly_lower_triangular_matrix,
)

# ---------------------------------------------------------------------------
# Supported nonlinear mechanisms
# ---------------------------------------------------------------------------

_MECHANISMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
	"tanh": np.tanh,
	"quadratic": lambda x: x**2 * np.sign(x),  # sign-preserving to avoid runaway values
	"cubic": lambda x: x**3,
}

NonlinearMechanism = Literal["tanh", "quadratic", "cubic"]


def generate_nonlinear_dag_data(
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	noise_scale: float = 1.0,
	weight_low: float = 0.5,
	weight_high: float = 2.0,
	mechanism: NonlinearMechanism = "tanh",
	seed: int = 7,
) -> SyntheticDataset:
	"""Generate observations from a random DAG with nonlinear additive-noise SEMs.

	Each node is generated as:

		X_j = f( sum_i  w_ij * X_i ) + eps_j,   eps_j ~ N(0, noise_scale^2)

	where f is the chosen nonlinear mechanism applied element-wise to the
	weighted sum of parent values.  Root nodes (no parents) are pure Gaussian
	noise, identical to the linear case.

	Parameters
	----------
	n_samples:
		Number of i.i.d. observations to draw.
	n_nodes:
		Number of variables (nodes) in the DAG.
	edge_prob:
		Bernoulli probability that any potential parent edge exists.
	noise_scale:
		Standard deviation of the additive Gaussian noise for each variable.
	weight_low, weight_high:
		Bounds for the uniform distribution from which edge weights are drawn.
		Signs are randomised independently.
	mechanism:
		Nonlinear activation applied to the weighted parent sum before adding
		noise.  One of ``"tanh"``, ``"quadratic"``, ``"cubic"``.
	seed:
		Random seed for full reproducibility.

	Returns
	-------
	SyntheticDataset
		Container with the generated DataFrame, ground-truth adjacency matrix
		(lower-triangular int array), and node names.
	"""
	if n_samples <= 0:
		raise ValueError("n_samples must be positive")
	if n_nodes <= 1:
		raise ValueError("n_nodes must be greater than 1")
	if not 0.0 <= edge_prob <= 1.0:
		raise ValueError("edge_prob must be between 0 and 1")
	if noise_scale <= 0:
		raise ValueError("noise_scale must be positive")
	if weight_low <= 0 or weight_high <= 0 or weight_low >= weight_high:
		raise ValueError("weight bounds must be positive and weight_low < weight_high")
	if mechanism not in _MECHANISMS:
		raise ValueError(f"mechanism must be one of {list(_MECHANISMS)}")

	f = _MECHANISMS[mechanism]
	rng = np.random.default_rng(seed)
	adjacency = _strictly_lower_triangular_matrix(n_nodes=n_nodes, edge_prob=edge_prob, rng=rng)

	weights = rng.uniform(weight_low, weight_high, size=(n_nodes, n_nodes))
	signs = rng.choice(np.array([-1.0, 1.0]), size=(n_nodes, n_nodes))
	weighted_adjacency = adjacency * weights * signs

	data_matrix = np.zeros((n_samples, n_nodes), dtype=float)
	for node_idx in range(n_nodes):
		parent_indices = np.where(adjacency[node_idx] == 1)[0]
		noise = rng.normal(loc=0.0, scale=noise_scale, size=n_samples)
		if parent_indices.size == 0:
			data_matrix[:, node_idx] = noise
			continue

		parent_values = data_matrix[:, parent_indices]
		parent_weights = weighted_adjacency[node_idx, parent_indices]
		weighted_sum = parent_values @ parent_weights          # shape (n_samples,)
		data_matrix[:, node_idx] = f(weighted_sum) + noise

	node_names = [f"X{i}" for i in range(n_nodes)]

	import pandas as pd
	data = pd.DataFrame(data_matrix, columns=node_names)

	graph = nx.DiGraph(adjacency)
	if not nx.is_directed_acyclic_graph(graph):
		raise RuntimeError("Generated graph is not a DAG")

	return SyntheticDataset(data=data, adjacency=adjacency, node_names=node_names)
