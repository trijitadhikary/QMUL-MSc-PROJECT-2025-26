"""Synthetic linear-Gaussian DAG data generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticDataset:
	"""Container for generated data and its ground-truth graph."""

	data: pd.DataFrame
	adjacency: np.ndarray
	node_names: list[str]


# ---------------------------------------------------------------------------
# Supported graph topology types
# ---------------------------------------------------------------------------

GraphType = Literal["erdos_renyi", "scale_free", "degree_bounded"]


# ---------------------------------------------------------------------------
# DAG adjacency generators (topology)
# ---------------------------------------------------------------------------

def _erdos_renyi_adjacency(
	n_nodes: int,
	edge_prob: float,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Erdős–Rényi DAG: each lower-triangular edge is present with prob edge_prob."""
	mask = rng.random((n_nodes, n_nodes)) < edge_prob
	return np.tril(mask, k=-1).astype(int)


def _scale_free_adjacency(
	n_nodes: int,
	edge_prob: float,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Barabási–Albert scale-free DAG via topological ordering.

	Generates an undirected BA graph, assigns a random topological ordering,
	and orients edges from lower-order to higher-order nodes.  The BA
	parameter *m* is set so expected edge count approximates
	``edge_prob * n * (n-1) / 2`` when possible.

	For small graphs where BA cannot match the target density, a lower bound
	m ≥ 1 is enforced and the actual density may differ from edge_prob.
	"""
	if n_nodes <= 2:
		# BA requires n > m; fall back to ER for tiny graphs.
		return _erdos_renyi_adjacency(n_nodes, edge_prob, rng)

	# Target expected edges (lower-triangular ER)
	target_edges = edge_prob * n_nodes * (n_nodes - 1) / 2

	# BA edges = m * (n_nodes - m), maximise over integer m in [1, n_nodes-2]
	candidates = [
		m for m in range(1, n_nodes - 1)
	]
	if not candidates:
		return _erdos_renyi_adjacency(n_nodes, edge_prob, rng)

	# Choose m that gives edges closest to target
	best_m = min(candidates, key=lambda m: abs(m * (n_nodes - m) - target_edges))
	best_m = max(1, min(best_m, n_nodes - 2))

	undirected = nx.barabasi_albert_graph(n=n_nodes, m=best_m, seed=rng)
	topo_order = rng.permutation(n_nodes)
	order_rank = {node: idx for idx, node in enumerate(topo_order)}

	adj = np.zeros((n_nodes, n_nodes), dtype=int)
	for u, v in undirected.edges():
		if order_rank[u] < order_rank[v]:
			adj[u, v] = 1
		else:
			adj[v, u] = 1

	return adj


def _degree_bounded_adjacency(
	n_nodes: int,
	edge_prob: float,
	rng: np.random.Generator,
	max_in_degree: int | None = None,
	max_out_degree: int | None = None,
) -> np.ndarray:
	"""Erdős–Rényi DAG with optional in‑/out‑degree caps.

	Edges are initially sampled with probability *edge_prob* from the lower
	triangle, then edges are greedily removed from nodes that exceed the
	degree limits until all constraints are satisfied.
	"""
	adj = _erdos_renyi_adjacency(n_nodes, edge_prob, rng)

	if max_in_degree is None and max_out_degree is None:
		return adj

	# Iteratively trim violating nodes.
	changed = True
	while changed:
		changed = False
		in_deg = adj.sum(axis=0)
		out_deg = adj.sum(axis=1)
		for v in range(n_nodes):
			if max_in_degree is not None and in_deg[v] > max_in_degree:
				# Remove incoming edges from random parents.
				parents = np.where(adj[:, v] == 1)[0]
				rng.shuffle(parents)
				for p in parents:
					if in_deg[v] <= max_in_degree:
						break
					adj[p, v] = 0
					in_deg[v] -= 1
					out_deg[p] -= 1
					changed = True
			if max_out_degree is not None and out_deg[v] > max_out_degree:
				# Remove outgoing edges to random children.
				children = np.where(adj[v, :] == 1)[0]
				rng.shuffle(children)
				for c in children:
					if out_deg[v] <= max_out_degree:
						break
					adj[v, c] = 0
					out_deg[v] -= 1
					in_deg[c] -= 1
					changed = True
	return adj


# ---------------------------------------------------------------------------
# Weighted DAG → data
# ---------------------------------------------------------------------------

def _sample_weights_and_data(
	adjacency: np.ndarray,
	n_samples: int,
	weight_low: float,
	weight_high: float,
	noise_scale: float,
	rng: np.random.Generator,
) -> tuple[pd.DataFrame, list[str]]:
	"""Given a binary DAG adjacency, sample edge weights and generate data."""
	n_nodes = adjacency.shape[0]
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
	return pd.DataFrame(data_matrix, columns=node_names), node_names


# ---------------------------------------------------------------------------
# Public generator
# ---------------------------------------------------------------------------

def generate_linear_gaussian_dag_data(
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	noise_scale: float = 1.0,
	weight_low: float = 0.5,
	weight_high: float = 2.0,
	seed: int = 7,
	graph_type: GraphType = "erdos_renyi",
	max_in_degree: int | None = None,
	max_out_degree: int | None = None,
) -> SyntheticDataset:
	"""Generate observations from a random DAG with linear-Gaussian mechanisms.

	Parameters
	----------
	graph_type:
		Topology of the underlying DAG:

		* ``"erdos_renyi"`` (default) — each lower-triangular edge is sampled
		  independently with probability *edge_prob*.
		* ``"scale_free"`` — Barabási–Albert preferential attachment,
		  oriented according to a random topological ordering.  The ``edge_prob``
		  parameter is approximated via the BA *m* parameter; actual edge count
		  may differ slightly.
		* ``"degree_bounded"`` — Erdős–Rényi with optional caps on
		  ``max_in_degree`` and/or ``max_out_degree``.
	max_in_degree:
		Maximum allowed in-degree per node.  Only used when
		``graph_type="degree_bounded"``.
	max_out_degree:
		Maximum allowed out-degree per node.  Only used when
		``graph_type="degree_bounded"``.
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

	rng = np.random.default_rng(seed)

	if graph_type == "scale_free":
		adjacency = _scale_free_adjacency(n_nodes, edge_prob, rng)
	elif graph_type == "degree_bounded":
		adjacency = _degree_bounded_adjacency(
			n_nodes, edge_prob, rng,
			max_in_degree=max_in_degree,
			max_out_degree=max_out_degree,
		)
	else:
		adjacency = _erdos_renyi_adjacency(n_nodes, edge_prob, rng)

	data, node_names = _sample_weights_and_data(
		adjacency, n_samples, weight_low, weight_high, noise_scale, rng,
	)

	graph = nx.DiGraph(adjacency)
	if not nx.is_directed_acyclic_graph(graph):
		raise RuntimeError("Generated graph is not a DAG")

	return SyntheticDataset(data=data, adjacency=adjacency, node_names=node_names)


def inject_noise(
	dataset: SyntheticDataset,
	snr: float | None = None,
	measurement_noise_scale: float | None = None,
	noise_type: Literal["additive", "measurement"] = "additive",
	seed: int = 42,
) -> SyntheticDataset:
	"""Corrupt a clean dataset with additional noise.

	Two modes are supported:

	* ``"additive"`` — adds zero-mean Gaussian noise to every observation.
	  The noise scale is derived from ``snr`` (signal-to-noise ratio) so that
	  the injected std = per-column signal std / snr.  Alternatively, pass
	  ``measurement_noise_scale`` directly as an absolute std.

	* ``"measurement"`` — models each observed variable as a noisy version of
	  its true value: X_obs = X_true + eps, where eps ~ N(0, scale^2).
	  The scale is determined the same way as for additive noise.

	Parameters
	----------
	dataset:
		The clean ``SyntheticDataset`` returned by the generator.
	snr:
		Target signal-to-noise ratio (> 0). SNR is defined per column as
		std(signal) / std(noise).  Provide either ``snr`` or
		``measurement_noise_scale``, not both.
	measurement_noise_scale:
		Absolute standard deviation of the injected noise applied uniformly
		to all variables.  Provide either this or ``snr``, not both.
	noise_type:
		``"additive"`` or ``"measurement"`` (see above).  Both modes produce
		identically structured output; the distinction is semantic and affects
		how the noise scale is interpreted in experiments.
	seed:
		Random seed for reproducibility.

	Returns
	-------
	SyntheticDataset
		A new dataset with the same adjacency and node names but corrupted
		observations.  The original dataset is not modified.
	"""
	if (snr is None) == (measurement_noise_scale is None):
		raise ValueError("Provide exactly one of 'snr' or 'measurement_noise_scale'.")
	if snr is not None and snr <= 0:
		raise ValueError("snr must be positive.")
	if measurement_noise_scale is not None and measurement_noise_scale <= 0:
		raise ValueError("measurement_noise_scale must be positive.")
	if noise_type not in {"additive", "measurement"}:
		raise ValueError("noise_type must be 'additive' or 'measurement'.")

	rng = np.random.default_rng(seed)
	data_matrix = dataset.data.to_numpy(dtype=float).copy()

	if snr is not None:
		# Derive per-column noise std so that std(signal) / std(noise) == snr.
		signal_stds = data_matrix.std(axis=0)
		# Avoid division by zero for constant columns (shouldn't occur in practice).
		signal_stds = np.where(signal_stds == 0, 1.0, signal_stds)
		noise_stds = signal_stds / snr
	else:
		noise_stds = np.full(data_matrix.shape[1], measurement_noise_scale)

	noise = rng.normal(loc=0.0, scale=noise_stds, size=data_matrix.shape)
	corrupted = data_matrix + noise

	corrupted_df = pd.DataFrame(corrupted, columns=dataset.node_names)
	return SyntheticDataset(
		data=corrupted_df,
		adjacency=dataset.adjacency,
		node_names=dataset.node_names,
	)