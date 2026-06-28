"""Soft-prior-augmented greedy score-based causal discovery (GES variant).

Implements a greedy DAG search that maximises a combined score:

    S_total(G | D) = BIC(G | D) − Σ_{(i,j)∈P} λ_ij · I[G violates prior (i,j)]

where the BIC term rewards data fit and the prior penalty term reduces the
score whenever the graph violates a stated prior belief.

The search follows the standard greedy hill-climbing pattern used in GES:

1. Start with an empty DAG.
2. Repeatedly apply the single-edge operation (add / remove / reverse) that
   most increases S_total, subject to acyclicity.
3. Stop when no improving operation exists.

The BIC local score for node j with parent set PA(j) under a linear Gaussian
SEM is:

    BIC_j = −(n/2) · log(RSS_j / n) − (|PA(j)| + 1) / 2 · log(n)

where RSS_j is the residual sum of squares from an OLS regression of X_j on
its parents (plus intercept).  The global BIC is the sum of local scores.

This is a greedy local-search approximation of GES; it operates on DAGs
(not CPDAGs) and does not implement the full equivalence-class moves of the
original GES algorithm.  It faithfully captures the proposed soft-prior
scoring framework and serves as the score-based counterpart to the
continuous SoftPriorNOTEARS approach.
"""

from __future__ import annotations

import numpy as np

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import PriorKnowledgeSet, PriorStatement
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
	present_scale: float, absent_scale: float, edge_present: bool
) -> float:
	"""Return the effective multiplier for a statement's confidence."""
	return present_scale if edge_present else absent_scale


def _effective_weight(s: PriorStatement, prior_scale: float, use_confidence_as_scale: bool) -> float:
	"""Return the effective penalty weight for a single statement.

	When ``use_confidence_as_scale=True``, uses per-edge ``s.penalty_weight``
	directly.  Otherwise returns ``prior_scale × λ_ij`` (current behaviour).
	"""
	return s.penalty_weight if use_confidence_as_scale else prior_scale * s.confidence


def _prior_penalty(
	adj: np.ndarray,
	priors: PriorKnowledgeSet,
	present_scale: float = 1.0,
	absent_scale: float = 1.0,
	prior_scale: float = 1.0,
	use_confidence_as_scale: bool = False,
) -> float:
	"""Total prior penalty for a binary adjacency matrix.

	A statement is violated when:
	  - ``edge_present=True``  and adj[i, j] = 0  (claimed edge is missing)
	  - ``edge_present=False`` and adj[i, j] = 1  (forbidden edge is present)

	Each violation contributes ``W_ij × scale`` where ``W_ij`` is the
	effective weight (see ``_effective_weight``) and ``scale`` is
	``present_scale`` / ``absent_scale``.

	Returns a non-negative float; subtracted from the BIC in S_total.
	"""
	penalty = 0.0
	for s in priors.statements:
		edge_in_graph = bool(adj[s.i, s.j])
		violated = (s.edge_present and not edge_in_graph) or (
			not s.edge_present and edge_in_graph
		)
		if violated:
			scale = _scale_for_statement(present_scale, absent_scale, s.edge_present)
			penalty += _effective_weight(s, prior_scale, use_confidence_as_scale) * scale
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
) -> float:
	"""Change in prior penalty if adj[i, j] is set to new_val.

	The effective weight per statement is computed by ``_effective_weight``
	(see ``_prior_penalty``).
	"""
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
		scale = _scale_for_statement(present_scale, absent_scale, s.edge_present)
		w = _effective_weight(s, prior_scale, use_confidence_as_scale)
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
	"""
	n, d = X.shape
	if initial_adj is not None:
		adj = initial_adj.copy()
	else:
		adj = np.zeros((d, d), dtype=int)

	# Cache current local BIC scores (pre-loaded edges if initial_adj was given).
	local_scores = np.array([_bic_local(X, j, list(np.where(adj[:, j] == 1)[0])) for j in range(d)])
	current_penalty = _prior_penalty(adj, priors, present_penalty_scale, absent_penalty_scale)

	# Build prior-guided edge sets if requested.
	present_prior_edges: set[tuple[int, int]] = set()
	absent_prior_edges: set[tuple[int, int]] = set()
	if prior_search_order:
		for s in priors.statements:
			if s.edge_present:
				present_prior_edges.add((s.i, s.j))
			else:
				absent_prior_edges.add((s.i, s.j))

	improved = True
	while improved:
		improved = False
		best_delta = 0.0
		best_op: tuple | None = None  # ("add"/"remove"/"reverse", i, j)

		# ---------- ADD phase ----------
		# Build candidate ADD edges (i, j) where adj[i, j] == 0 and i != j.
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
					add_candidates.append((i, j))  # deprioritise
				else:
					add_candidates.append((i, j))

		for i, j in add_candidates:
			adj[i, j] = 1
			if _is_acyclic(adj):
				new_parents_j = list(np.where(adj[:, j] == 1)[0])
				delta_bic = (
					_bic_local(X, j, new_parents_j) - local_scores[j]
				)
				adj[i, j] = 0  # restore before penalty delta
				delta_pen = _delta_prior_penalty(adj, priors, i, j, 1, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale)
				adj[i, j] = 1  # restore for the code below
				delta = delta_bic - delta_pen
				if delta > best_delta:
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
					adj[i, j] = 1  # restore before penalty delta
					delta_pen = _delta_prior_penalty(adj, priors, i, j, 0, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale)
					adj[i, j] = 0  # restore for the code below
					delta = delta_bic - delta_pen
					if delta > best_delta:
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
						adj[i, j] = 1  # restore before penalty delta
						adj[j, i] = 0
						delta_pen = (
							_delta_prior_penalty(adj, priors, i, j, 0, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale)
							+ _delta_prior_penalty(adj, priors, j, i, 1, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale)
						)
						adj[i, j] = 0  # restore for the code below
						adj[j, i] = 1
						delta = delta_bic - delta_pen
						if delta > best_delta:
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
			current_penalty = _prior_penalty(adj, priors, present_penalty_scale, absent_penalty_scale, prior_scale, use_confidence_as_scale)
			improved = True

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
) -> AlgorithmResult:
	"""Run soft-prior greedy score-based search on a pre-generated dataset.

	The combined score maximised is:

	    S_total(G | D) = BIC(G | D) − Σ penalty_ij(G)

	where ``penalty_ij(G)`` is the effective weight of statement (i,j) when
	the graph violates it (zero otherwise).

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
	)

	return AlgorithmResult(
		algorithm="SoftPriorGES",
		estimated_adjacency=adj,
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
