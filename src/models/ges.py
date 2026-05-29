"""GES (Greedy Equivalence Search) wrapper for causal discovery experiments.

Uses the causal-learn implementation of GES with BIC scoring.  Accepts a
pre-generated ``SyntheticDataset`` and returns a standardised
``AlgorithmResult``.
"""

from __future__ import annotations

import numpy as np
from causallearn.search.ScoreBased.GES import ges

from src.generators.linear_gaussian import SyntheticDataset
from src.models.result import AlgorithmResult, causallearn_graph_to_adjacency


def run_ges(
	dataset: SyntheticDataset,
	score_func: str = "local_score_BIC",
) -> AlgorithmResult:
	"""Run GES on a pre-generated dataset.

	GES is a score-based, two-phase algorithm (forward greedy addition then
	backward greedy deletion) that searches for the CPDAG of the Markov
	equivalence class maximising the BIC score.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	score_func:
		Scoring function passed to causal-learn's GES.  Supported options:
		``"local_score_BIC"`` (default), ``"local_score_BDeu"``,
		``"local_score_CV_general"``, ``"local_score_marginal_general"``.

	Returns
	-------
	AlgorithmResult
		Standardised result with estimated binary adjacency matrix.
	"""
	data_matrix = dataset.data.to_numpy(dtype=float)

	record = ges(data_matrix, score_func=score_func)

	estimated_adj = causallearn_graph_to_adjacency(np.asarray(record["G"].graph))

	return AlgorithmResult(
		algorithm="GES",
		estimated_adjacency=estimated_adj,
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
