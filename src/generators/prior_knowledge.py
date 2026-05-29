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
	"""
	i: int
	j: int
	edge_present: bool
	confidence: float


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
	"""
	statements: list[PriorStatement]
	n_nodes: int
	error_rate: float
	coverage: float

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
	seed: int = 0,
) -> PriorKnowledgeSet:
	"""Derive prior statements from a ground-truth adjacency matrix.

	Parameters
	----------
	adjacency:
		Square binary (0/1) integer array of shape (n, n).  Entry [i, j] = 1
		means there is a true edge i→j.  Must be a DAG (acyclic).
	coverage:
		Fraction of all directed pairs (i≠j) for which a prior statement is
		generated.  1.0 means a statement for every pair; 0.5 means a random
		half.  Must be in (0, 1].
	error_rate:
		Fraction of generated statements that are deliberately flipped
		(``edge_present`` is negated) to simulate incorrect prior knowledge.
		Must be in [0, 1).
	include_absent_edges:
		If ``True``, statements about edges that are truly absent are included
		(subject to ``coverage``).  Set to ``False`` to generate only
		positive (edge-exists) priors.
	confidence_scheme:
		How confidence weights are assigned:

		* ``"fixed"``          — all statements get ``fixed_confidence``.
		* ``"uniform_random"`` — each λ_ij ~ Uniform(0.1, 1.0).
		* ``"tiered"``         — each λ_ij drawn from {0.3, 0.6, 0.9}
		  (weak / moderate / strong).
	fixed_confidence:
		Confidence value used when ``confidence_scheme="fixed"``.
		Must be in (0, 1].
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

	rng = np.random.default_rng(seed)

	# ------------------------------------------------------------------
	# 1. Build the candidate pool of (i, j) pairs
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
	total_directed_pairs = n * (n - 1)  # i ≠ j

	# ------------------------------------------------------------------
	# 2. Sample pairs according to coverage
	# ------------------------------------------------------------------
	n_to_select = max(1, round(coverage * total_directed_pairs))
	n_to_select = min(n_to_select, len(all_pairs))

	selected_indices = rng.choice(len(all_pairs), size=n_to_select, replace=False)
	selected_pairs = [all_pairs[k] for k in selected_indices]

	# ------------------------------------------------------------------
	# 3. Assign confidence weights
	# ------------------------------------------------------------------
	confidences = _assign_confidences(
		n_statements=n_to_select,
		scheme=confidence_scheme,
		fixed_confidence=fixed_confidence,
		rng=rng,
	)

	# ------------------------------------------------------------------
	# 4. Determine ground-truth edge_present for each selected pair
	# ------------------------------------------------------------------
	edge_present_flags = np.array(
		[bool(adjacency[i, j]) for i, j in selected_pairs], dtype=bool
	)

	# ------------------------------------------------------------------
	# 5. Introduce controlled errors by flipping edge_present
	# ------------------------------------------------------------------
	n_errors = round(error_rate * n_to_select)
	if n_errors > 0:
		error_indices = rng.choice(n_to_select, size=n_errors, replace=False)
		edge_present_flags[error_indices] = ~edge_present_flags[error_indices]

	# ------------------------------------------------------------------
	# 6. Assemble PriorStatement objects
	# ------------------------------------------------------------------
	statements: list[PriorStatement] = [
		PriorStatement(
			i=i,
			j=j,
			edge_present=bool(ep),
			confidence=float(conf),
		)
		for (i, j), ep, conf in zip(selected_pairs, edge_present_flags, confidences)
	]

	actual_coverage = n_to_select / total_directed_pairs if total_directed_pairs > 0 else 0.0

	return PriorKnowledgeSet(
		statements=statements,
		n_nodes=n,
		error_rate=error_rate,
		coverage=actual_coverage,
	)
