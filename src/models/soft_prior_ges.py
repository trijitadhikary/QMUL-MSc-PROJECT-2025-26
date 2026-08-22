"""Soft-prior-augmented greedy score-based causal discovery (GES variant)."""

from __future__ import annotations

from typing import Literal

ConfidencePenaltyForm = Literal["linear", "squared", "neg_log"]
"""How the effective weight (``penalty_weight`` or ``prior_scale × confidence``)
maps to the penalty contribution for each violated prior statement:

- ``"linear"``: ``w`` — proportional to weight (default)
- ``"squared"``: ``w²`` — high-weight priors dominate
- ``"neg_log"``: ``−log(w + ε)`` — low-weight violations hurt more,
  penalising the algorithm for unexpected errors on uncertain priors.
"""

# Minimum meaningful score improvement.  Any delta smaller than this is
# treated as zero to avoid infinite oscillation when floating-point noise
# from the reachability-based penalty recomputation exactly cancels the BIC
# change (common with rich priors on near-symmetric edges).
_SCORE_TOLERANCE: float = 1e-10

import numpy as np

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import (
	AgreementMode,
	PriorKnowledgeSet,
	PriorStatement,
	check_violation,
	compute_reachability,
	update_prior_confidences,
)
from src.models.result import AlgorithmResult


# ---------------------------------------------------------------------------
# BIC local scoring (linear Gaussian)
# ---------------------------------------------------------------------------

def _bic_local(X: np.ndarray, j: int, parents: list[int]) -> float:
	"""BIC local score for node j given parent set.

	Parameters
	----------
	X:
		Data matrix (n × d).
	j:
		Index of the target node.
	parents:
		Indices of current parent nodes for j.

	Returns
	-------
	float
		Local BIC score (higher is better).
	"""
	n = X.shape[0]
	y = X[:, j]
	if len(parents) == 0:
		rss = float(np.sum((y - y.mean()) ** 2))
		k = 1
	else:
		X_pa = np.column_stack([X[:, parents], np.ones(n)])
		beta, _, _, _ = np.linalg.lstsq(X_pa, y, rcond=None)
		residuals = y - X_pa @ beta
		rss = float(np.sum(residuals ** 2))
		k = len(parents) + 1  # parent weights + intercept

	rss = max(rss, 1e-10)  # numerical guard
	return -(n / 2.0) * np.log(rss / n) - (k / 2.0) * np.log(n)


def _bic_total(X: np.ndarray, adj: np.ndarray) -> float:
	"""Sum of local BIC scores over all nodes."""
	d = adj.shape[0]
	score = 0.0
	for j in range(d):
		parents = list(np.where(adj[:, j] == 1)[0])
		score += _bic_local(X, j, parents)
	return score


# ---------------------------------------------------------------------------
# Prior penalty (discrete)
# ---------------------------------------------------------------------------

def _scale_for_statement(
	present_scale: float, absent_scale: float,
	edge_present: bool, prior_type: str = "edge"
) -> float:
	"""Return the effective multiplier for a statement's confidence.

	For ``"ancestor"`` and ``"temporal_order"`` priors, the ``present_scale``
	is used (these are "positive" claims that something *should* hold).
	"""
	if prior_type in ("ancestor", "temporal_order"):
		return present_scale
	return present_scale if edge_present else absent_scale


def _effective_weight(
	s: PriorStatement,
	prior_scale: float,
	use_confidence_as_scale: bool,
	confidence_penalty_form: ConfidencePenaltyForm = "linear",
) -> float:
	"""Return the effective penalty weight for a single statement.

	When ``use_confidence_as_scale=True``, uses per-edge ``s.penalty_weight``
	directly.  Otherwise returns ``prior_scale × λ_ij``.

	The *confidence_penalty_form* controls how the raw weight is transformed.

	Parameters
	----------
	s:
		Prior statement.
	prior_scale:
		Global multiplier.
	use_confidence_as_scale:
		If True, use ``s.penalty_weight`` instead of
		``prior_scale × s.confidence``.
	confidence_penalty_form:
		Transformation applied to the raw weight:

		- ``"linear"``: identity (default)
		- ``"squared"``: ``raw²``
		- ``"neg_log"``: ``−log(max(raw, 1e-10))``
	"""
	raw = s.penalty_weight if use_confidence_as_scale else prior_scale * s.confidence
	if confidence_penalty_form == "linear":
		return raw
	if confidence_penalty_form == "squared":
		return raw * raw
	# neg_log
	return -np.log(max(raw, 1e-10))


def _prior_penalty(
	adj: np.ndarray,
	priors: PriorKnowledgeSet,
	present_scale: float = 1.0,
	absent_scale: float = 1.0,
	prior_scale: float = 1.0,
	use_confidence_as_scale: bool = False,
	confidence_penalty_form: ConfidencePenaltyForm = "linear",
) -> float:
	"""Total prior penalty for a binary adjacency matrix.

	Violates are checked via ``check_violation`` which handles all
	``prior_type`` values (``"edge"``, ``"ancestor"``,
	``"temporal_order"``).

	Each violation contributes ``W_ij × scale`` where ``W_ij`` is the
	effective weight (see ``_effective_weight``) and ``scale`` is
	``present_scale`` / ``absent_scale``.

	Returns a non-negative float; subtracted from the BIC in S_total.
	"""
	penalty = 0.0
	need_reach = priors.has_rich_priors()
	reach = compute_reachability(adj) if need_reach else None
	for s in priors.statements:
		if check_violation(adj, s, reach):
			scale = _scale_for_statement(present_scale, absent_scale, s.edge_present, s.prior_type)
			penalty += _effective_weight(s, prior_scale, use_confidence_as_scale, confidence_penalty_form) * scale
	return penalty


def _delta_prior_penalty(
	adj: np.ndarray,
	priors: PriorKnowledgeSet,
	i: int,
	j: int,
	new_val: int,
	present_scale: float = 1.0,
	absent_scale: float = 1.0,
	prior_scale: float = 1.0,
	use_confidence_as_scale: bool = False,
	confidence_penalty_form: ConfidencePenaltyForm = "linear",
) -> float:
	"""Change in prior penalty if adj[i, j] is set to new_val.

	For edge-type priors the delta is computed efficiently by checking
	only statements at (i,j).  For ancestor/temporal priors the change
	cannot be localised to a single entry (a single edge flip can create
	or destroy many paths), so the full penalty is recomputed.
	"""
	if priors.has_rich_priors():
		old_pen = _prior_penalty(adj, priors, present_scale, absent_scale,
								prior_scale, use_confidence_as_scale, confidence_penalty_form)
		adj[i, j] = new_val
		new_pen = _prior_penalty(adj, priors, present_scale, absent_scale,
								prior_scale, use_confidence_as_scale, confidence_penalty_form)
		adj[i, j] = 1 - new_val  # restore
		return new_pen - old_pen

	delta = 0.0
	for s in priors.statements:
		if s.i != i or s.j != j:
			continue
		old_violated = (s.edge_present and not adj[i, j]) or (
			not s.edge_present and adj[i, j]
		)
		new_violated = (s.edge_present and not new_val) or (
			not s.edge_present and new_val
		)
		scale = _scale_for_statement(present_scale, absent_scale, s.edge_present, s.prior_type)
		w = _effective_weight(s, prior_scale, use_confidence_as_scale, confidence_penalty_form)
		if old_violated and not new_violated:
			delta -= w * scale  # penalty reduced
		elif not old_violated and new_violated:
			delta += w * scale  # penalty increased
	return delta


# ---------------------------------------------------------------------------
# Acyclicity check
# ---------------------------------------------------------------------------

def _is_acyclic(adj: np.ndarray) -> bool:
	"""Check DAG property via topological sort (Kahn's algorithm)."""
	d = adj.shape[0]
	in_degree = adj.sum(axis=0).copy()
	queue = [v for v in range(d) if in_degree[v] == 0]
	visited = 0
	while queue:
		v = queue.pop()
		visited += 1
		for u in range(d):
			if adj[v, u] == 1:
				in_degree[u] -= 1
				if in_degree[u] == 0:
					queue.append(u)
	return visited == d


# ---------------------------------------------------------------------------
# Greedy hill-climbing search
# ---------------------------------------------------------------------------

def _greedy_dag_search(
	X: np.ndarray,
	priors: PriorKnowledgeSet,
	prior_scale: float,
	present_penalty_scale: float = 1.0,
	absent_penalty_scale: float = 1.0,
	prior_search_order: bool = False,
	skip_absent_prior_edges: bool = False,
	initial_adj: np.ndarray | None = None,
	use_confidence_as_scale: bool = False,
	confidence_penalty_form: ConfidencePenaltyForm = "linear",
	bayesian_update_eta: float = 0.0,
	bayesian_update_rounds: int = 2,
	bayesian_confidence_min: float = 0.05,
	bayesian_confidence_max: float = 1.0,
) -> np.ndarray:
	"""Greedy hill-climbing maximising BIC − prior_penalty.

	When ``use_confidence_as_scale=False`` (default), the penalty is
	``prior_scale × Σ λ_ij × I[violated]``.
	When ``use_confidence_as_scale=True``, it is ``Σ α_ij × I[violated]``
	where α_ij = ``s.penalty_weight``, per-edge, replacing the global scale.

	Considers three operations at each step:
	  - Add edge i → j (if not present and result is acyclic)
	  - Remove edge i → j (if present)
	  - Reverse edge i → j to j → i (if present and result is acyclic)

	Stops when no single-edge operation improves the total score.

	When ``prior_search_order=True``, the forward (ADD) phase is reordered:
	present-prior edges are evaluated first and absent-prior edges are moved
	to the end of the candidate list.

	When ``skip_absent_prior_edges=True`` (only meaningful with
	``prior_search_order=True``), absent-prior edges are skipped entirely
	rather than just deprioritised.  This creates a stronger structural
	constraint (used by the two-stage hybrid in its strictest variant).

	When ``initial_adj`` is provided, the search starts from that adjacency
	matrix instead of the empty graph.

	The asymmetric scales let the user assign different penalty weights
	for present vs. absent prior statements, which is especially useful
	for directional priors (orientation mode).

	When ``bayesian_update_eta > 0``, the search runs in multiple rounds:
	after each greedy search finishes, confidences are updated based on the
	final graph and the search is re-started with updated priors.  The
	binary adjacency matrix is used as the weight matrix for agreement
	signal (1.0 = edge present, 0.0 = absent).
	"""
	n, d = X.shape
	current_priors = priors

	num_rounds = bayesian_update_rounds if bayesian_update_eta > 0 else 1

	for _round in range(num_rounds):
		if initial_adj is not None and _round > 0:
			init = initial_adj.copy()
		else:
			init = initial_adj.copy() if initial_adj is not None else None

		if init is not None:
			adj = init
		else:
			adj = np.zeros((d, d), dtype=int)

		# Cache current local BIC scores.
		local_scores = np.array([_bic_local(X, j, list(np.where(adj[:, j] == 1)[0])) for j in range(d)])

		# Build prior-guided edge sets if requested.
		# Only edge-type priors affect search ordering.
		present_prior_edges: set[tuple[int, int]] = set()
		absent_prior_edges: set[tuple[int, int]] = set()
		if prior_search_order:
			for s in current_priors.statements:
				if s.prior_type != "edge":
					continue
				if s.edge_present:
					present_prior_edges.add((s.i, s.j))
				else:
					absent_prior_edges.add((s.i, s.j))

		improved = True
		while improved:
			improved = False
			best_delta = 0.0
			best_op: tuple | None = None

			# ---------- ADD phase ----------
			add_candidates: list[tuple[int, int]] = []
			for i in range(d):
				for j in range(d):
					if i == j or adj[i, j] == 1:
						continue
					if prior_search_order and skip_absent_prior_edges and (i, j) in absent_prior_edges:
						continue
					if prior_search_order and (i, j) in present_prior_edges:
						add_candidates.insert(0, (i, j))
					elif prior_search_order and (i, j) in absent_prior_edges:
						add_candidates.append((i, j))
					else:
						add_candidates.append((i, j))

			for i, j in add_candidates:
				adj[i, j] = 1
				if _is_acyclic(adj):
					new_parents_j = list(np.where(adj[:, j] == 1)[0])
					delta_bic = (
						_bic_local(X, j, new_parents_j) - local_scores[j]
					)
					adj[i, j] = 0
					delta_pen = _delta_prior_penalty(adj, current_priors, i, j, 1, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale, confidence_penalty_form)
					adj[i, j] = 1
					delta = delta_bic - delta_pen
					if delta > best_delta + _SCORE_TOLERANCE:
						best_delta = delta
						best_op = ("add", i, j)
				adj[i, j] = 0

			# ---------- REMOVE / REVERSE phase ----------
			for i in range(d):
				for j in range(d):
					if i == j:
						continue

					# ---------- REMOVE edge i → j ----------
					if adj[i, j] == 1:
						adj[i, j] = 0
						new_parents_j = list(np.where(adj[:, j] == 1)[0])
						delta_bic = (
							_bic_local(X, j, new_parents_j) - local_scores[j]
						)
						adj[i, j] = 1
						delta_pen = _delta_prior_penalty(adj, current_priors, i, j, 0, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale, confidence_penalty_form)
						adj[i, j] = 0
						delta = delta_bic - delta_pen
						if delta > best_delta + _SCORE_TOLERANCE:
							best_delta = delta
							best_op = ("remove", i, j)
						adj[i, j] = 1

						# ---------- REVERSE edge i → j → j → i ----------
						adj[i, j] = 0
						adj[j, i] = 1
						if _is_acyclic(adj):
							new_parents_j = list(np.where(adj[:, j] == 1)[0])
							new_parents_i = list(np.where(adj[:, i] == 1)[0])
							delta_bic = (
								_bic_local(X, j, new_parents_j) - local_scores[j]
								+ _bic_local(X, i, new_parents_i) - local_scores[i]
							)
							adj[i, j] = 1
							adj[j, i] = 0
							delta_pen = (
								_delta_prior_penalty(adj, current_priors, i, j, 0, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale, confidence_penalty_form)
								+ _delta_prior_penalty(adj, current_priors, j, i, 1, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale, confidence_penalty_form)
							)
							adj[i, j] = 0
							adj[j, i] = 1
							delta = delta_bic - delta_pen
							if delta > best_delta + _SCORE_TOLERANCE:
								best_delta = delta
								best_op = ("reverse", i, j)
						adj[i, j] = 1
						adj[j, i] = 0

			# Apply best operation found.
			if best_op is not None:
				op, i, j = best_op
				if op == "add":
					adj[i, j] = 1
					local_scores[j] = _bic_local(
						X, j, list(np.where(adj[:, j] == 1)[0])
					)
				elif op == "remove":
					adj[i, j] = 0
					local_scores[j] = _bic_local(
						X, j, list(np.where(adj[:, j] == 1)[0])
					)
				elif op == "reverse":
					adj[i, j] = 0
					adj[j, i] = 1
					local_scores[j] = _bic_local(
						X, j, list(np.where(adj[:, j] == 1)[0])
					)
					local_scores[i] = _bic_local(
						X, i, list(np.where(adj[:, i] == 1)[0])
					)
				improved = True

		# Update confidences after each round (except the last).
		if _round < num_rounds - 1 and bayesian_update_eta > 0:
			W_binary = adj.astype(float)
			current_priors = update_prior_confidences(
				current_priors, W_binary,
				eta=bayesian_update_eta,
				agreement_mode="continuous",
				confidence_min=bayesian_confidence_min,
				confidence_max=bayesian_confidence_max,
			)
			initial_adj = adj.copy()

	return adj


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

def _build_initial_adj_from_priors(
	d: int,
	priors: PriorKnowledgeSet,
) -> np.ndarray:
	"""Build an initial adjacency matrix with present-prior edges pre-inserted.

	Edges that would create cycles are silently skipped.  The result is used
	by the two-stage hybrid (Stage 1) and by ``run_soft_prior_ges`` when
	``force_present_prior_edges=True``.
	"""
	adj = np.zeros((d, d), dtype=int)
	for stmt in priors.statements:
		if stmt.edge_present and stmt.i != stmt.j:
			adj[stmt.i, stmt.j] = 1
			if not _is_acyclic(adj):
				adj[stmt.i, stmt.j] = 0
	return adj


def run_soft_prior_ges(
	dataset: SyntheticDataset,
	priors: PriorKnowledgeSet,
	prior_scale: float = 1.0,
	present_penalty_scale: float = 1.0,
	absent_penalty_scale: float = 1.0,
	prior_search_order: bool = False,
	initial_adj: np.ndarray | None = None,
	use_confidence_as_scale: bool = False,
	confidence_penalty_form: ConfidencePenaltyForm = "linear",
	bayesian_update_eta: float = 0.0,
	bayesian_update_rounds: int = 2,
	bayesian_confidence_min: float = 0.05,
	bayesian_confidence_max: float = 1.0,
) -> AlgorithmResult:
	"""Run soft-prior greedy score-based search on a pre-generated dataset.

	The combined score maximised is:

	    S_total(G | D) = BIC(G | D) − Σ penalty_ij(G)

	where ``penalty_ij(G)`` is the effective weight of statement (i,j) when
	the graph violates it (zero otherwise).

	When ``bayesian_update_eta > 0``, the search runs in multiple rounds.
	After each greedy search completes, prior confidences are updated based
	on the agreement between the final graph and each prior statement, then
	the search is re-started from the previous graph with the updated
	confidences.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	priors:
		``PriorKnowledgeSet`` from ``generate_prior_knowledge``.
	prior_scale:
		Global multiplier for the prior penalty term when
		``use_confidence_as_scale=False`` (default).  Set to 0 to recover
		standard greedy BIC search.  Ignored when ``use_confidence_as_scale=True``.
	present_penalty_scale:
		Multiplier on the weight of *present* (edge-exists) statements.
		Used to asymmetrically weight forward vs. reverse directional priors.
	absent_penalty_scale:
		Multiplier on the weight of *absent* (edge-forbidden) statements.
		Used to asymmetrically weight forward vs. reverse directional priors.
	prior_search_order:
		If True, present-prior edges are evaluated first during the ADD
		phase and absent-prior edges are skipped.  This biases the search
		toward adding known structure before exploring uncertain territory.
	use_confidence_as_scale:
		If ``True``, use per-edge ``s.penalty_weight`` instead of
		``prior_scale × s.confidence``.  ``prior_scale`` parameter is
		ignored.
	confidence_penalty_form:
		How the effective weight maps to penalty contribution:

		- ``"linear"``: ``w`` — proportional to confidence (default)
		- ``"squared"``: ``w²`` — high-confidence priors dominate
		- ``"neg_log"``: ``−log(w+ε)`` — low-confidence violations hurt more
	bayesian_update_eta:
		Learning rate for Bayesian confidence updating.  0.0 (default)
		disables the multi-round search.
	bayesian_update_rounds:
		Number of greedy-search + confidence-update rounds.
	bayesian_confidence_min:
		Lower bound for Bayesian-updated confidence values.
	bayesian_confidence_max:
		Upper bound for Bayesian-updated confidence values.

	Returns
	-------
	AlgorithmResult
		Standardised result with binary estimated adjacency matrix.
	"""
	if prior_scale < 0:
		raise ValueError("prior_scale must be non-negative.")
	if present_penalty_scale < 0:
		raise ValueError("present_penalty_scale must be non-negative.")
	if absent_penalty_scale < 0:
		raise ValueError("absent_penalty_scale must be non-negative.")

	X = dataset.data.to_numpy(dtype=float)

	adj = _greedy_dag_search(
		X=X, priors=priors, prior_scale=prior_scale,
		present_penalty_scale=present_penalty_scale,
		absent_penalty_scale=absent_penalty_scale,
		prior_search_order=prior_search_order,
		initial_adj=initial_adj,
		use_confidence_as_scale=use_confidence_as_scale,
		confidence_penalty_form=confidence_penalty_form,
		bayesian_update_eta=bayesian_update_eta,
		bayesian_update_rounds=bayesian_update_rounds,
		bayesian_confidence_min=bayesian_confidence_min,
		bayesian_confidence_max=bayesian_confidence_max,
	)

	return AlgorithmResult(
		algorithm="SoftPriorGES",
		estimated_adjacency=adj.T,  # CONVENTION FIX: emit [child, parent]
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
