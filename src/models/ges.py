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

# ── Monkey-patch causallearn BIC score bug ──────────────────────────────
# causallearn's local_score_BIC_from_cov at:
#   causallearn/score/LocalScoreFunction.py:140
# does:
#   sigma = float(cov[i, i] - yX @ XX_inv @ yX.T)
# which fails with newer numpy because the matmul returns a 2-D (1x1) array
# and float() refuses to convert it.
#
# We patch the reference in the GES module so that when ges() resolves the
# name `local_score_BIC_from_cov` it gets our fixed version.  The patched
# function preserves __name__ so LocalScoreClass correctly routes through
# the cov-based code path.

from causallearn.search.ScoreBased import GES as _GES  # noqa: E402


def _patched_local_score_BIC_from_cov(Data, i, PAi, parameters=None):
    cov, n = Data

    if parameters is None:
        lambda_value = 0.5
    else:
        lambda_value = parameters["lambda_value"]

    sigma = cov[i, i]
    if len(PAi) > 0:
        yX = cov[np.ix_([i], PAi)]
        XX = cov[np.ix_(PAi, PAi)]
        try:
            XX_inv = np.linalg.inv(XX)
        except np.linalg.LinAlgError:
            XX_inv = np.linalg.pinv(XX)
        sigma = float(np.asarray(cov[i, i] - yX @ XX_inv @ yX.T).squeeze())

    if sigma <= 0:
        sigma = np.finfo(float).eps

    likelihood = -0.5 * n * (1 + np.log(sigma))
    penalty = lambda_value * (len(PAi) + 1) * np.log(n)
    return likelihood - penalty


_patched_local_score_BIC_from_cov.__name__ = "local_score_BIC_from_cov"
_patched_local_score_BIC_from_cov.__qualname__ = "local_score_BIC_from_cov"
_GES.local_score_BIC_from_cov = _patched_local_score_BIC_from_cov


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
