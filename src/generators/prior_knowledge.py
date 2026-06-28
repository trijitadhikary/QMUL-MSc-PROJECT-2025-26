"""Prior knowledge generator for soft-prior causal discovery experiments.

Derives a set of prior statements from a ground-truth adjacency matrix,
assigns confidence weights, and optionally introduces controlled errors to
simulate incomplete or unreliable domain knowledge.

Each prior statement is a ``PriorStatement`` with fields::

    (i, j, edge_present, confidence)

where ``edge_present=True`` means the prior claims edge i→j exists, and
``False`` means it claims the edge is absent.  ``confidence`` (λ_ij) is a
float in (0, 1] that controls how strongly the statement penalises violations
in the soft-prior scoring objective:

    S_total(G|D) = S(G|D) + Σ_{(i,j)∈P} λ_ij · penalty_ij(G)

Two prior modes are supported:

* ``"adjacency"`` (default) — samples statements from all directed pairs
  (i≠j), covering both present and absent edges according to *coverage*.
* ``"orientation"`` — for each true edge i→j, generates a *pair* of
  statements: one claiming i→j is **present** and one claiming j→i is
  **absent**, providing direct directional signal.  This mode only
  considers pairs that correspond to true edges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PriorStatement:
	"""A single prior belief about one directed edge.

	Attributes
	----------
	i, j:
		Node indices.  The statement concerns the directed edge i → j.
	edge_present:
		``True``  — prior claims edge i→j **exists**.
		``False`` — prior claims edge i→j is **absent**.
	confidence:
		λ_ij ∈ (0, 1].  Higher values impose a stronger penalty on graphs
		that violate this statement.
	penalty_weight:
		Per-edge scale α_ij that replaces the global ``prior_scale`` when
		``use_confidence_as_scale=True`` in model calls.  Default 1.0 is
		effectively neutral (no per-edge modulation).
	"""
	i: int
	j: int
	edge_present: bool
	confidence: float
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

		Entry [i, j] > 0 means there is a prior statement about edge i→j.
		The sign encodes direction: positive = edge claimed present,
		negative = edge claimed absent.  Zero means no prior for that pair.
		"""
		mat = np.zeros((self.n_nodes, self.n_nodes), dtype=float)
		for s in self.statements:
			mat[s.i, s.j] = s.confidence if s.edge_present else -s.confidence
		return mat

	def present_statements(self) -> list[PriorStatement]:
		"""Statements that claim an edge *exists*."""
		return [s for s in self.statements if s.edge_present]

	def absent_statements(self) -> list[PriorStatement]:
		"""Statements that claim an edge is *absent*."""
		return [s for s in self.statements if not s.edge_present]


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

def generate_prior_knowledge(
	adjacency: np.ndarray,
	coverage: float = 1.0,
	error_rate: float = 0.0,
	include_absent_edges: bool = True,
	confidence_scheme: ConfidenceScheme = "fixed",
	fixed_confidence: float = 0.9,
	prior_mode: PriorMode = "adjacency",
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
		Fraction of pairs to cover.  Interpretation depends on ``prior_mode``:

		* ``"adjacency"`` — fraction of all directed pairs (i≠j).
		* ``"orientation"`` — fraction of true edges.

		Must be in (0, 1].
	error_rate:
		Fraction of generated statements that are deliberately flipped
		(``edge_present`` is negated) to simulate incorrect prior knowledge.
		Must be in [0, 1).
	include_absent_edges:
		Only used in ``"adjacency"`` mode.  If ``True``, statements about
		edges that are truly absent are included (subject to *coverage*).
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
		``"adjacency"`` (default) or ``"orientation"``.

		* **"adjacency"** — samples from all directed pairs (i≠j) according
		  to *coverage*, preserving ground-truth edge presence/absence.
		* **"orientation"** — for each sampled true edge i→j, generates
		  *two* statements: ``(i,j, present=True)`` and ``(j,i, present=False)``.
		  This directly encodes directional signal.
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
	if per_edge_scale_scheme is not None and per_edge_scale_scheme not in (
		"random", "uniform", "correctness_proportional"
	):
		raise ValueError(
			f"per_edge_scale_scheme must be None, 'random', 'uniform', "
			f"or 'correctness_proportional', got {per_edge_scale_scheme!r}."
		)

	rng = np.random.default_rng(seed)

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
			PriorStatement(i=i, j=j, edge_present=bool(ep), confidence=float(conf), penalty_weight=float(pw))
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
			i=i,
			j=j,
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
