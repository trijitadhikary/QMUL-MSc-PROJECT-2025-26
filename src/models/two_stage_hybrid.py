"""Two-stage hybrid causal discovery.

Stage 1 — **Priors as structural constraints on the skeleton**:
A greedy DAG search with prior-informed test ordering (``prior_search_order``)
evaluates present-prior edges first during the ADD phase and deprioritises
absent-prior edges to the end of the candidate list.  The penalty mechanism
guides the search toward a skeleton that respects the prior's adjacency claims.
The resulting DAG is converted to an undirected skeleton.

Stage 2 — **Priors as soft preferences for orientation**:
The skeleton from Stage 1 is applied as a hard mask to SoftPriorNOTEARS.
Only edges present in the skeleton receive non-zero weight, but the prior
penalty now acts as a soft preference for one direction over the other.
NOTEARS's continuous optimisation chooses the orientation that best fits the
data while respecting the soft prior bias.

The same prior knowledge thus plays a fundamentally different role in each
stage — structural constraint (via score + ordering) in Stage 1, soft
directional preference in Stage 2.
"""

from __future__ import annotations

import numpy as np

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import PriorKnowledgeSet
from src.models.result import AlgorithmResult
from src.models.soft_prior_ges import _greedy_dag_search
from src.models.soft_prior_notears import run_soft_prior_notears


def run_two_stage_hybrid(
	dataset: SyntheticDataset,
	priors: PriorKnowledgeSet,
	prior_scale: float = 1.0,
	present_penalty_scale: float = 1.0,
	absent_penalty_scale: float = 1.0,
	lambda1: float = 0.1,
	present_sharpness: float = 2.0,
	present_penalty_shape: str = "exp",
	prior_penalty_mode: str = "additive",
	orient_from_weights: bool = False,
	top_k_edges: int | None = None,
	w_threshold: float = 0.3,
	use_confidence_as_scale: bool = False,
	bayesian_update_eta: float = 0.0,
	bayesian_update_threshold: float = 0.1,
	bayesian_update_freq: int = 5,
	bayesian_confidence_min: float = 0.05,
	bayesian_confidence_max: float = 1.0,
) -> AlgorithmResult:
	"""Run the two-stage hybrid causal discovery algorithm.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	priors:
		``PriorKnowledgeSet`` from ``generate_prior_knowledge``.
	prior_scale:
		Global multiplier for the prior penalty in *both* stages.
		Ignored when ``use_confidence_as_scale=True``.
	present_penalty_scale:
		Multiplier on present-statement confidences.
	absent_penalty_scale:
		Multiplier on absent-statement confidences.
	lambda1:
		L1 regularisation strength for Stage 2 (NOTEARS).
	present_sharpness:
		α in exp(−α·w²) for NOTEARS present-prior penalty.
	present_penalty_shape:
		Shape function for NOTEARS present-prior penalties.
	prior_penalty_mode:
		Prior penalty mode for NOTEARS (``"additive"`` or ``"multiplicative"``).
	orient_from_weights:
		If ``True``, resolve 2-cycles via larger absolute weight.
	w_threshold:
		Post-processing threshold for NOTEARS weights.

	Returns
	-------
	AlgorithmResult
		Standardised result with binary estimated adjacency matrix.
	"""
	if prior_scale < 0:
		raise ValueError("prior_scale must be non-negative.")
	if lambda1 < 0:
		raise ValueError("lambda1 must be non-negative.")

	X = dataset.data.to_numpy(dtype=float)

	# ------------------------------------------------------------------
	# Stage 1: Prior-constrained skeleton via GES with prior-informed
	#           test ordering (prior_search_order=True).
	#
	#   - present-prior edges are evaluated first in ADD phase.
	#   - absent-prior edges are deprioritised (not skipped), so the
	#     penalty mechanism still decides whether they are worth adding.
	#   - the prior penalty steers the score throughout.
	#
	# The result is a DAG; we extract the undirected skeleton from it.
	# ------------------------------------------------------------------
	stg1_dag = _greedy_dag_search(
		X=X,
		priors=priors,
		prior_scale=prior_scale,
		present_penalty_scale=present_penalty_scale,
		absent_penalty_scale=absent_penalty_scale,
		prior_search_order=True,
		skip_absent_prior_edges=False,
		use_confidence_as_scale=use_confidence_as_scale,
	)

	skeleton = ((stg1_dag + stg1_dag.T) > 0).astype(np.float64)
	np.fill_diagonal(skeleton, 0.0)

	# ------------------------------------------------------------------
	# Stage 2: Soft-prior orientation via NOTEARS, constrained to the
	#           skeleton from Stage 1.
	#
	#   - only edges present in the skeleton are allowed (hard mask).
	#   - the same priors now act as soft direction preferences.
	# ------------------------------------------------------------------
	result = run_soft_prior_notears(
		dataset=dataset,
		priors=priors,
		lambda1=lambda1,
		prior_scale=prior_scale,
		present_sharpness=present_sharpness,
		absent_penalty_scale=absent_penalty_scale,
		present_penalty_shape=present_penalty_shape,
		prior_penalty_mode=prior_penalty_mode,
		orient_from_weights=orient_from_weights,
		top_k_edges=top_k_edges,
		w_threshold=w_threshold,
		skeleton_mask=skeleton,
		use_confidence_as_scale=use_confidence_as_scale,
		bayesian_update_eta=bayesian_update_eta,
		bayesian_update_threshold=bayesian_update_threshold,
		bayesian_update_freq=bayesian_update_freq,
		bayesian_confidence_min=bayesian_confidence_min,
		bayesian_confidence_max=bayesian_confidence_max,
	)

	return AlgorithmResult(
		algorithm="TwoStageHybrid",
		estimated_adjacency=result.estimated_adjacency,
		true_adjacency=result.true_adjacency,
		data=result.data,
		node_names=result.node_names,
	)
