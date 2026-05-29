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