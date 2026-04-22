"""Synthetic linear-Gaussian DAG data generators."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticDataset:
	"""Container for generated data and its ground-truth graph."""

	data: pd.DataFrame
	adjacency: np.ndarray
	node_names: list[str]


def _strictly_lower_triangular_matrix(
	n_nodes: int,
	edge_prob: float,
	rng: np.random.Generator,
) -> np.ndarray:
	mask = rng.random((n_nodes, n_nodes)) < edge_prob
	return np.tril(mask, k=-1).astype(int)


def generate_linear_gaussian_dag_data(
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	noise_scale: float = 1.0,
	weight_low: float = 0.5,
	weight_high: float = 2.0,
	seed: int = 7,
) -> SyntheticDataset:
	"""Generate observations from a random DAG with linear-Gaussian mechanisms."""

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

	rng = np.random.default_rng(seed)
	adjacency = _strictly_lower_triangular_matrix(n_nodes=n_nodes, edge_prob=edge_prob, rng=rng)

	# Randomize signed edge strengths while preserving acyclicity order.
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
		data_matrix[:, node_idx] = parent_values @ parent_weights + noise

	node_names = [f"X{i}" for i in range(n_nodes)]
	data = pd.DataFrame(data_matrix, columns=node_names)

	# Acyclicity guard for future generator extensions.
	graph = nx.DiGraph(adjacency)
	if not nx.is_directed_acyclic_graph(graph):
		raise RuntimeError("Generated graph is not a DAG")

	return SyntheticDataset(data=data, adjacency=adjacency, node_names=node_names)