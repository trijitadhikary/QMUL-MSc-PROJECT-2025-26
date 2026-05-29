"""Baseline causal discovery experiment using the PC algorithm."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc

from src.generators.linear_gaussian import SyntheticDataset, generate_linear_gaussian_dag_data


@dataclass(frozen=True)
class PCExperimentResult:
	"""Result payload for a single synthetic PC run."""

	data: pd.DataFrame
	true_adjacency: np.ndarray
	estimated_graph_matrix: np.ndarray
	node_names: list[str]


def run_pc_on_synthetic_data(
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	alpha: float = 0.05,
	seed: int = 7,
) -> PCExperimentResult:
	"""Generate synthetic data, run PC, and return both true and estimated structures."""

	dataset: SyntheticDataset = generate_linear_gaussian_dag_data(
		n_samples=n_samples,
		n_nodes=n_nodes,
		edge_prob=edge_prob,
		seed=seed,
	)

	cg = pc(
		dataset.data.to_numpy(),
		alpha=alpha,
		indep_test="fisherz",
		show_progress=False,
		node_names=dataset.node_names,
	)

	estimated = np.asarray(cg.G.graph)
	return PCExperimentResult(
		data=dataset.data,
		true_adjacency=dataset.adjacency,
		estimated_graph_matrix=estimated,
		node_names=dataset.node_names,
	)


def main() -> None:
	result = run_pc_on_synthetic_data()
	print("PC experiment completed")
	print(f"samples={len(result.data)}, nodes={len(result.node_names)}")
	print("True adjacency shape:", result.true_adjacency.shape)
	print("Estimated graph matrix shape:", result.estimated_graph_matrix.shape)


if __name__ == "__main__":
	main()