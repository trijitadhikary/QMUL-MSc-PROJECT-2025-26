"""Prior knowledge generator for soft-prior causal discovery experiments.

Derives a set of prior statements from a ground-truth adjacency matrix,
assigns confidence weights, and optionally introduces controlled errors to
simulate incomplete or unreliable domain knowledge.

Each prior statement is a ``PriorStatement`` with fields::

    (i, j, prior_type, edge_present, confidence)

The ``prior_type`` determines the kind of constraint:

* ``"edge"`` (default) — claims edge i→j exists (``edge_present=True``)
  or is absent (``edge_present=False``).  The violation check is a direct
  lookup of the adjacency entry ``adj[i, j]``.
* ``"ancestor"`` — claims node *i* is an **ancestor** of node *j* (there
  exists a directed path from i to j).  Violated when no such path exists.
* ``"temporal_order"`` — claims node *i* occurs **before** node *j*
  (i precedes j temporally, meaning j is **not** an ancestor of i).
  Violated when there is a directed path from j to i.

``confidence`` (λ_ij) is a float in (0, 1] that controls how strongly the
statement penalises violations in the soft-prior scoring objective::

    S_total(G|D) = S(G|D) + Σ_{(i,j)∈P} λ_ij · penalty_ij(G)

Two edge-level prior modes are supported:

* ``"adjacency"`` (default) — samples edge statements from all directed
  pairs (i≠j), covering both present and absent edges according to *coverage*.
* ``"orientation"`` — for each true edge i→j, generates a *pair* of
  edge statements: one claiming i→j is **present** and one claiming j→i
  is **absent**, providing direct directional signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

PriorType = Literal["edge", "ancestor", "temporal_order"]
"""The kind of constraint a prior statement encodes.

- ``"edge"`` — claims about a single directed edge (present or absent).
- ``"ancestor"`` — claims node *i* is an ancestor of node *j*.
- ``"temporal_order"`` — claims node *i* precedes node *j* (j is not an
  ancestor of i).
"""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PriorStatement:
	"""A single prior belief.

	For ``prior_type="edge"`` (default), the belief is about one directed
	edge i→j.  For ``prior_type="ancestor"`` it is a path-level claim,
	and for ``prior_type="temporal_order"`` it is an ordering constraint.

	Attributes
	----------
	i, j:
		Node indices.
	prior_type:
		Type of constraint (``"edge"``, ``"ancestor"``,
		``"temporal_order"``).
	edge_present:
		Only meaningful for ``prior_type="edge"``.
		``True`` means edge i→j is claimed **present**;
		``False`` means it is claimed **absent**.
	confidence:
		λ_ij ∈ (0, 1].  Higher values impose a stronger penalty on graphs
		that violate this statement.
	penalty_weight:
		Per-statement scale α_ij that replaces the global ``prior_scale``
		when ``use_confidence_as_scale=True`` in model calls.
	"""
	i: int
	j: int
	prior_type: PriorType = "edge"
	edge_present: bool = True
	confidence: float = 0.9
	penalty_weight: float = 1.0


@dataclass(frozen=True)
class PriorKnowledgeSet:
	"""Full collection of prior statements for one experiment.

	Attributes
	----------
	statements:
		List of ``PriorStatement`` objects.
	n_nodes:
		Number of variables, kept for downstream convenience.
	error_rate:
		Fraction of statements that were deliberately corrupted (informational).
	coverage:
		Fraction of all possible directed pairs (i≠j) that have a statement.
		In ``"orientation"`` mode this is the fraction of true edges covered.
	prior_mode:
		``"adjacency"`` or ``"orientation"``.
	"""
	statements: list[PriorStatement]
	n_nodes: int
	error_rate: float
	coverage: float
	prior_mode: str = "adjacency"

	# ------------------------------------------------------------------
	# Convenience views
	# ------------------------------------------------------------------

	def as_confidence_matrix(self) -> np.ndarray:
		"""Return an (n, n) float matrix of confidence weights.

		Entry [i, j] > 0 means there is a prior statement about edge i→j
		or an ancestor/ordering constraint involving (i, j).
		The sign encodes direction: positive = edge/path claimed present,
		negative = edge/path claimed absent.  Zero means no prior for that pair.
		Only ``"edge"``-type statements are signed; non-edge types are encoded
		as positive confidence (ancestor/temporal = structural claim).
		"""
		mat = np.zeros((self.n_nodes, self.n_nodes), dtype=float)
		for s in self.statements:
			if s.prior_type == "edge":
				mat[s.i, s.j] = s.confidence if s.edge_present else -s.confidence
			elif s.prior_type in ("ancestor", "temporal_order"):
				mat[s.i, s.j] = s.confidence
		return mat

	def present_statements(self) -> list[PriorStatement]:
		"""Edge-type statements that claim an edge *exists*."""
		return [s for s in self.statements if s.prior_type == "edge" and s.edge_present]

	def absent_statements(self) -> list[PriorStatement]:
		"""Edge-type statements that claim an edge is *absent*."""
		return [s for s in self.statements if s.prior_type == "edge" and not s.edge_present]

	def has_rich_priors(self) -> bool:
		"""Whether the set includes non-edge (ancestor/temporal) priors."""
		return any(s.prior_type in ("ancestor", "temporal_order") for s in self.statements)


# ---------------------------------------------------------------------------
# Reachability and violation checking
# ---------------------------------------------------------------------------

def compute_reachability(adj: np.ndarray) -> np.ndarray:
	"""Transitive closure (reachability) of a binary adjacency matrix.

	Uses Floyd-Warshall.  ``reach[i, j] == 1`` iff there is a directed
	path from i to j in the graph represented by ``adj``.
	"""
	n = adj.shape[0]
	reach = adj.astype(bool, copy=True)
	np.fill_diagonal(reach, True)
	for k in range(n):
		reach_k = reach[k, :]
		for i in range(n):
			if reach[i, k]:
				reach[i, :] |= reach_k
	return reach.astype(int)


def check_violation(adj: np.ndarray, statement: PriorStatement,
					reachability: np.ndarray | None = None) -> bool:
	"""Check whether the given DAG violates a prior statement.

	Parameters
	----------
	adj:
		Binary adjacency matrix of the estimated graph.
	statement:
		Prior statement to check.
	reachability:
		Pre-computed transitive closure (see ``compute_reachability``).
		If ``None``, it is computed on the fly (only needed for
		``"ancestor"`` and ``"temporal_order"`` types).

	Returns
	-------
	bool
		``True`` if the graph violates the statement.
	"""
	if statement.prior_type == "edge":
		present = bool(adj[statement.i, statement.j])
		return bool(present != statement.edge_present)

	# Non-edge priors need the transitive closure.
	if reachability is None:
		reachability = compute_reachability(adj)

	if statement.prior_type == "ancestor":
		# violated when i is NOT an ancestor of j
		return bool(reachability[statement.i, statement.j] == 0)

	if statement.prior_type == "temporal_order":
		# violated when j IS an ancestor of i (reverse path exists)
		return bool(reachability[statement.j, statement.i] == 1)

	raise ValueError(f"Unknown prior_type: {statement.prior_type!r}")


# ---------------------------------------------------------------------------
# Confidence weight schemes
# ---------------------------------------------------------------------------

ConfidenceScheme = Literal["fixed", "uniform_random", "tiered"]
PerEdgeScaleScheme = Literal["random", "uniform", "correctness_proportional"]
PriorMode = Literal["adjacency", "orientation"]

_TIERED_LEVELS = [0.3, 0.6, 0.9]  # weak / moderate / strong


def _assign_confidences(
	n_statements: int,
	scheme: ConfidenceScheme,
	fixed_confidence: float,
	rng: np.random.Generator,
) -> np.ndarray:
	if scheme == "fixed":
		return np.full(n_statements, fixed_confidence)
	if scheme == "uniform_random":
		return rng.uniform(0.1, 1.0, size=n_statements)
	if scheme == "tiered":
		return rng.choice(np.array(_TIERED_LEVELS), size=n_statements)
	raise ValueError(f"Unknown confidence scheme: {scheme!r}")


def _compute_penalty_weights(
	n_statements: int,
	scheme: PerEdgeScaleScheme,
	confidences: np.ndarray,
	is_correct: np.ndarray | None,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Compute per-edge penalty weights α_ij.

	Parameters
	----------
	n_statements:
		Number of prior statements.
	scheme:
		One of ``"random"``, ``"uniform"``, ``"correctness_proportional"``.
	confidences:
		λ_ij values for each statement (shape ``(n_statements,)``).
	is_correct:
		Boolean array indicating whether each statement matches ground truth
		(used by ``"correctness_proportional"``).  ``None`` for other schemes.
	rng:
		Random generator instance.

	Returns
	-------
	np.ndarray
		Penalty weight per statement.
	"""
	if scheme == "random":
		alpha = rng.uniform(0.1, 2.0, size=n_statements)
		return alpha * confidences
	if scheme == "uniform":
		return confidences  # α_ij = 1 ⇒ penalty_weight = confidence
	if scheme == "correctness_proportional":
		if is_correct is None:
			raise ValueError("is_correct required for correctness_proportional scheme.")
		alpha = np.where(is_correct, 2.0, 0.5)
		return alpha * confidences
	raise ValueError(f"Unknown per-edge scale scheme: {scheme!r}")


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

_bayes_update_counter = [0]

AgreementMode = Literal["binary", "continuous"]

def update_prior_confidences(
	priors: PriorKnowledgeSet,
	W: np.ndarray,
	eta: float = 0.2,
	agreement_mode: AgreementMode = "continuous",
	agreement_threshold: float = 0.1,
	confidence_min: float = 0.05,
	confidence_max: float = 1.0,
) -> PriorKnowledgeSet:
	"""Bayesian update of prior confidences based on current NOTEARS weights.

	For each prior statement, computes an *agreement* score ∈ [0, 1]
	reflecting how well the current weight matrix supports the statement,
	then adjusts confidence:

	    λ_new = clip(λ · exp(η · (agreement − 0.5)), λ_min, λ_max)

	Two agreement modes are available:

	**``"binary"``** (original):
	- Present edge prior: agreement = 1 if ``|W[i,j]| > agreement_threshold``.
	- Absent edge prior:  agreement = 1 if ``|W[i,j]| < agreement_threshold``.

	**``"continuous"``** (recommended):
	- Present edge prior: agreement = ``|W[i,j]| / max(|W|)``.
	- Absent edge prior:  agreement = ``1 − |W[i,j]| / max(|W|)``.

	The continuous mode is more robust because it reacts to the *relative*
	strength of each edge compared to others, avoiding the problem that all
	weights are small early in optimisation.

	Parameters
	----------
	priors:
		Current prior knowledge set.
	W:
		Current NOTEARS weight matrix.
	eta:
		Learning rate — larger values produce faster confidence adjustments.
		0.0 means no update (identity).
	agreement_mode:
		``"binary"`` — uses a fixed absolute threshold.
		``"continuous"`` — uses relative weight magnitude (default).
	agreement_threshold:
		Weight magnitude threshold (only used in ``"binary"`` mode).
	confidence_min, confidence_max:
		Bounds for the updated confidence values.
	"""
	max_w = np.max(np.abs(W)) if W.size > 0 else 0.0
	new_statements: list[PriorStatement] = []
	for s in priors.statements:
		w_abs = abs(W[s.i, s.j])
		if agreement_mode == "binary":
			if s.edge_present:
				agreement = 1.0 if w_abs > agreement_threshold else 0.0
			else:
				agreement = 1.0 if w_abs < agreement_threshold else 0.0
		else:
			norm = w_abs / max_w if max_w > 1e-12 else 0.0
			agreement = norm if s.edge_present else 1.0 - norm
		new_conf = s.confidence * np.exp(eta * (agreement - 0.5))
		new_conf = float(np.clip(new_conf, confidence_min, confidence_max))
		new_statements.append(PriorStatement(
			i=s.i, j=s.j, prior_type=s.prior_type,
			edge_present=s.edge_present,
			confidence=new_conf,
			penalty_weight=s.penalty_weight,
		))
	return PriorKnowledgeSet(
		statements=new_statements,
		n_nodes=priors.n_nodes,
		error_rate=priors.error_rate,
		coverage=priors.coverage,
		prior_mode=priors.prior_mode,
	)


def generate_prior_knowledge(
	adjacency: np.ndarray,
	coverage: float = 1.0,
	error_rate: float = 0.0,
	include_absent_edges: bool = True,
	confidence_scheme: ConfidenceScheme = "fixed",
	fixed_confidence: float = 0.9,
	prior_mode: PriorMode = "adjacency",
	prior_type: PriorType = "edge",
	per_edge_scale_scheme: PerEdgeScaleScheme | None = None,
	seed: int = 0,
) -> PriorKnowledgeSet:
	"""Derive prior statements from a ground-truth adjacency matrix.

	Parameters
	----------
	adjacency:
		Square binary (0/1) integer array of shape (n, n).  Entry [i, j] = 1
		means there is a true edge i→j.  Must be a DAG (acyclic).
	coverage:
		Fraction of pairs to cover.  For ``prior_type="edge"`` this is the
		fraction of all directed pairs (i≠j) in ``"adjacency"`` mode or
		fraction of true edges in ``"orientation"`` mode.  For
		``prior_type="ancestor"`` or ``"temporal_order"`` it is the fraction
		of all unordered pairs (i<j).  Must be in (0, 1].
	error_rate:
		Fraction of generated statements that are deliberately corrupted.
		For edge priors, ``edge_present`` is negated.  For ancestor priors,
		a true ancestor relationship is flipped to "not an ancestor"
		(and vice versa for false claims).  For temporal ordering priors,
		the existence of a reverse path is similarly flipped.
		Must be in [0, 1).
	include_absent_edges:
		Only used when ``prior_type="edge"`` in ``"adjacency"`` mode.
		If ``True``, statements about edges that are truly absent are
		included (subject to coverage).
	confidence_scheme:
		How confidence weights λ_ij are assigned:

		* ``"fixed"``          — all statements get ``fixed_confidence``.
		* ``"uniform_random"`` — each λ_ij ~ Uniform(0.1, 1.0).
		* ``"tiered"``         — each λ_ij drawn from {0.3, 0.6, 0.9}
		  (weak / moderate / strong).
	fixed_confidence:
		Confidence value used when ``confidence_scheme="fixed"``.
		Must be in (0, 1].
	prior_mode:
		Only meaningful when ``prior_type="edge"``.
		``"adjacency"`` (default) or ``"orientation"``.
	prior_type:
		Type of prior constraint to generate:

		* ``"edge"`` (default) — edge-level present/absent statements.
		* ``"ancestor"`` — ancestor-relationship statements.
		* ``"temporal_order"`` — temporal-precedence statements.
	per_edge_scale_scheme:
		How per-edge penalty weights α_ij are computed (replaces global
		``prior_scale`` in models when ``use_confidence_as_scale=True``):

		* ``None`` — no per-edge scaling (backward compatible).
		* ``"random"`` — α_ij ~ Uniform(0.1, 2.0), independent of confidence.
		* ``"uniform"`` — α_ij = 1.0 for all edges.
		* ``"correctness_proportional"`` — α_ij = 2.0 for **correct**
		  statements, 0.5 for **incorrect** (flipped) statements.
	seed:
		Random seed for reproducibility.

	Returns
	-------
	PriorKnowledgeSet
		Structured collection of prior statements ready for use in the
		soft-prior scoring framework.

	Raises
	------
	ValueError
		On invalid parameter combinations.
	"""

	# CONVENTION FIX: caller passes adjacency[child, parent]; this module
	# treats [i, j] as i -> j, so transpose on entry.
	adjacency = np.asarray(adjacency).T
	adjacency = np.asarray(adjacency, dtype=int)
	n = adjacency.shape[0]
	if adjacency.ndim != 2 or adjacency.shape[1] != n:
		raise ValueError("adjacency must be a square 2-D array.")
	if not (0.0 < coverage <= 1.0):
		raise ValueError("coverage must be in (0, 1].")
	if not (0.0 <= error_rate < 1.0):
		raise ValueError("error_rate must be in [0, 1).")
	if not (0.0 < fixed_confidence <= 1.0):
		raise ValueError("fixed_confidence must be in (0, 1].")
	if confidence_scheme not in ("fixed", "uniform_random", "tiered"):
		raise ValueError("confidence_scheme must be 'fixed', 'uniform_random', or 'tiered'.")
	if prior_mode not in ("adjacency", "orientation"):
		raise ValueError("prior_mode must be 'adjacency' or 'orientation'.")
	if prior_type not in ("edge", "ancestor", "temporal_order"):
		raise ValueError("prior_type must be 'edge', 'ancestor', or 'temporal_order'.")
	if prior_type in ("ancestor", "temporal_order") and prior_mode != "adjacency":
		raise ValueError(f"prior_mode must be 'adjacency' for prior_type='{prior_type}'.")
	if per_edge_scale_scheme is not None and per_edge_scale_scheme not in (
		"random", "uniform", "correctness_proportional"
	):
		raise ValueError(
			f"per_edge_scale_scheme must be None, 'random', 'uniform', "
			f"or 'correctness_proportional', got {per_edge_scale_scheme!r}."
		)

	rng = np.random.default_rng(seed)

	# ------------------------------------------------------------------
	# Rich prior types: ancestor and temporal_order
	# These are path-level or ordering constraints that apply to all
	# ordered pairs (i,j) with i != j.
	# ------------------------------------------------------------------
	if prior_type in ("ancestor", "temporal_order"):
		reach = compute_reachability(adjacency)
		n = adjacency.shape[0]
		all_pairs = [(i, j) for i in range(n) for j in range(n) if i != j]

		# Determine which pairs are "correct" (match the true graph)
		# and which are "incorrect" for the given prior type.
		if prior_type == "ancestor":
			correct_pairs = [(i, j) for i, j in all_pairs if reach[i, j] == 1]
			incorrect_pairs = [(i, j) for i, j in all_pairs if reach[i, j] == 0]
		else:  # temporal_order: i precedes j => j is NOT ancestor of i
			correct_pairs = [(i, j) for i, j in all_pairs if reach[j, i] == 0]
			incorrect_pairs = [(i, j) for i, j in all_pairs if reach[j, i] == 1]

		if len(correct_pairs) == 0:
			return PriorKnowledgeSet(
				statements=[], n_nodes=n, error_rate=error_rate,
				coverage=0.0, prior_mode=prior_mode,
			)

		total = len(correct_pairs) + (len(incorrect_pairs) if error_rate > 0 else 0)
		n_to_select = max(1, round(coverage * n * (n - 1)))
		n_to_select = min(n_to_select, total)

		# Decide how many to take from correct vs incorrect.
		n_correct = max(1, round(n_to_select * (1 - error_rate)))
		n_incorrect = n_to_select - n_correct

		selected_ids: list[tuple[int, int]] = []
		if n_correct > 0 and len(correct_pairs) > 0:
			idx = rng.choice(len(correct_pairs), size=min(n_correct, len(correct_pairs)), replace=False)
			selected_ids.extend([correct_pairs[k] for k in idx])
		if n_incorrect > 0 and len(incorrect_pairs) > 0:
			idx = rng.choice(len(incorrect_pairs), size=min(n_incorrect, len(incorrect_pairs)), replace=False)
			selected_ids.extend([incorrect_pairs[k] for k in idx])

		rng.shuffle(selected_ids)
		n_selected = len(selected_ids)

		confidences = _assign_confidences(
			n_statements=n_selected,
			scheme=confidence_scheme,
			fixed_confidence=fixed_confidence,
			rng=rng,
		)

		if per_edge_scale_scheme is not None:
			# For rich priors, "correct" means the statement matches the
			# true graph for the given prior_type.
			is_correct = [
				(i, j) in correct_pairs for i, j in selected_ids
			]
			penalty_weights = _compute_penalty_weights(
				n_statements=n_selected,
				scheme=per_edge_scale_scheme,
				confidences=confidences,
				is_correct=np.array(is_correct, dtype=bool),
				rng=rng,
			)
		else:
			penalty_weights = confidences

		statements = [
			PriorStatement(
				i=i, j=j, prior_type=prior_type,
				edge_present=False,  # unused for rich types
				confidence=float(conf),
				penalty_weight=float(pw),
			)
			for (i, j), conf, pw in zip(selected_ids, confidences, penalty_weights)
		]

		actual_coverage = n_selected / (n * (n - 1))

		return PriorKnowledgeSet(
			statements=statements,
			n_nodes=n,
			error_rate=error_rate,
			coverage=actual_coverage,
			prior_mode=prior_mode,
		)

	# ------------------------------------------------------------------
	# Orientation mode: for each true edge i→j, emit a directional pair
	# of statements: (i,j,present) and (j,i,absent).
	# ------------------------------------------------------------------
	if prior_mode == "orientation":
		present_pairs = [
			(i, j)
			for i in range(n) for j in range(n)
			if i != j and adjacency[i, j] == 1
		]
		n_true_edges = len(present_pairs)
		if n_true_edges == 0:
			return PriorKnowledgeSet(
				statements=[], n_nodes=n, error_rate=error_rate,
				coverage=0.0, prior_mode=prior_mode,
			)

		n_to_select = max(1, round(coverage * n_true_edges))
		n_to_select = min(n_to_select, n_true_edges)

		selected_indices = rng.choice(n_true_edges, size=n_to_select, replace=False)
		selected_base_pairs = [present_pairs[k] for k in selected_indices]

		# Each true edge yields two directed statements: (i,j,present) + (j,i,absent)
		paired_stmts: list[tuple[int, int, bool]] = []
		for i, j in selected_base_pairs:
			paired_stmts.append((i, j, True))   # correct direction — present
			paired_stmts.append((j, i, False))  # reverse direction — absent

		n_statements = len(paired_stmts)
		confidences = _assign_confidences(
			n_statements=n_statements,
			scheme=confidence_scheme,
			fixed_confidence=fixed_confidence,
			rng=rng,
		)
		edge_present_flags = np.array([ep for _, _, ep in paired_stmts], dtype=bool)

		n_errors = round(error_rate * n_statements)
		if n_errors > 0:
			error_indices = rng.choice(n_statements, size=n_errors, replace=False)
			edge_present_flags[error_indices] = ~edge_present_flags[error_indices]

		# Compute per-edge penalty weights if requested.
		if per_edge_scale_scheme is not None:
			original_edge_present = np.array([ep for _, _, ep in paired_stmts], dtype=bool)
			is_correct = (edge_present_flags == original_edge_present)
			penalty_weights = _compute_penalty_weights(
				n_statements=n_statements,
				scheme=per_edge_scale_scheme,
				confidences=confidences,
				is_correct=is_correct,
				rng=rng,
			)
		else:
			penalty_weights = confidences  # penalty_weight=confidence acts as neutral 1.0

		statements: list[PriorStatement] = [
			PriorStatement(i=i, j=j, prior_type="edge", edge_present=bool(ep), confidence=float(conf), penalty_weight=float(pw))
			for (i, j, _), ep, conf, pw in zip(paired_stmts, edge_present_flags, confidences, penalty_weights)
		]

		actual_coverage = n_to_select / n_true_edges if n_true_edges > 0 else 0.0

		return PriorKnowledgeSet(
			statements=statements,
			n_nodes=n,
			error_rate=error_rate,
			coverage=actual_coverage,
			prior_mode=prior_mode,
		)

	# ------------------------------------------------------------------
	# Adjacency mode (original behaviour)
	# ------------------------------------------------------------------
	present_pairs = [
		(i, j)
		for i in range(n) for j in range(n)
		if i != j and adjacency[i, j] == 1
	]
	absent_pairs = (
		[
			(i, j)
			for i in range(n) for j in range(n)
			if i != j and adjacency[i, j] == 0
		]
		if include_absent_edges else []
	)
	all_pairs = present_pairs + absent_pairs
	total_directed_pairs = n * (n - 1)

	n_to_select = max(1, round(coverage * total_directed_pairs))
	n_to_select = min(n_to_select, len(all_pairs))

	selected_indices = rng.choice(len(all_pairs), size=n_to_select, replace=False)
	selected_pairs = [all_pairs[k] for k in selected_indices]

	confidences = _assign_confidences(
		n_statements=n_to_select,
		scheme=confidence_scheme,
		fixed_confidence=fixed_confidence,
		rng=rng,
	)

	edge_present_flags = np.array(
		[bool(adjacency[i, j]) for i, j in selected_pairs], dtype=bool
	)

	n_errors = round(error_rate * n_to_select)
	if n_errors > 0:
		error_indices = rng.choice(n_to_select, size=n_errors, replace=False)
		edge_present_flags[error_indices] = ~edge_present_flags[error_indices]

	if per_edge_scale_scheme is not None:
		original_edge_present = np.array(
			[bool(adjacency[i, j]) for i, j in selected_pairs], dtype=bool
		)
		is_correct = (edge_present_flags == original_edge_present)
		penalty_weights = _compute_penalty_weights(
			n_statements=n_to_select,
			scheme=per_edge_scale_scheme,
			confidences=confidences,
			is_correct=is_correct,
			rng=rng,
		)
	else:
		penalty_weights = confidences

	statements = [
		PriorStatement(
			i=i, j=j, prior_type="edge",
			edge_present=bool(ep),
			confidence=float(conf),
			penalty_weight=float(pw),
		)
		for (i, j), ep, conf, pw in zip(selected_pairs, edge_present_flags, confidences, penalty_weights)
	]

	actual_coverage = n_to_select / total_directed_pairs if total_directed_pairs > 0 else 0.0

	return PriorKnowledgeSet(
		statements=statements,
		n_nodes=n,
		error_rate=error_rate,
		coverage=actual_coverage,
		prior_mode=prior_mode,
	)
