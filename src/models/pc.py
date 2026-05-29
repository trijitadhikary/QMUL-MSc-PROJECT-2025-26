"""PC algorithm wrapper for causal discovery experiments.

Accepts a pre-generated ``SyntheticDataset`` (clean or noise-injected) and
returns a standardised ``AlgorithmResult``.  This decouples the algorithm
from data generation so the same wrapper can be used across all noise
regimes and data types.
"""

from __future__ import annotations

import numpy as np
from causallearn.search.ConstraintBased.PC import pc

from src.generators.linear_gaussian import SyntheticDataset
from src.models.result import AlgorithmResult, causallearn_graph_to_adjacency


def run_pc(
	dataset: SyntheticDataset,
	alpha: float = 0.05,
	indep_test: str = "fisherz",
) -> AlgorithmResult:
	"""Run the PC algorithm on a pre-generated dataset.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected — produced by any
		generator in ``src.generators``.
	alpha:
		Significance threshold for the conditional independence tests.
		Lower values → sparser graphs; higher values → denser graphs.
	indep_test:
		Independence test used by PC.  ``"fisherz"`` (Fisher's Z, linear
		Gaussian assumption) is the default.  Other causal-learn options
		include ``"chisq"``, ``"kci"``, and ``"d_separation"``.

	Returns
	-------
	AlgorithmResult
		Standardised result containing the estimated binary adjacency matrix,
		the ground-truth adjacency, the data, and metadata.
	"""
	if alpha <= 0 or alpha >= 1:
		raise ValueError("alpha must be in (0, 1).")

	data_matrix = dataset.data.to_numpy(dtype=float)

	cg = pc(
		data_matrix,
		alpha=alpha,
		indep_test=indep_test,
		show_progress=False,
		node_names=dataset.node_names,
	)

	estimated_adj = causallearn_graph_to_adjacency(np.asarray(cg.G.graph))

	return AlgorithmResult(
		algorithm="PC",
		estimated_adjacency=estimated_adj,
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
