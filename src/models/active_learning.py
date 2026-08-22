"""Active learning of prior knowledge for causal discovery.

Given a small budget of edges to label, which ones should an expert label
to most improve the final graph?  This module implements uncertainty-based
active learning to answer that question.

Approach
--------
1. Run GES on K bootstrap resamples of the data.
2. For each directed edge (i,j), compute the fraction of resamples where
   the edge is present.  Uncertainty = 1 - |2 * freq - 1|, which peaks at
   freq = 0.5 (maximum disagreement) and reaches 0 at freq ∈ {0, 1}
   (unanimous).
3. Select the edge with highest uncertainty, simulate an expert label
   from the ground truth, and add it as a prior.
4. Re-run SoftPriorGES with accumulated priors; measure adjF1.
5. Repeat until budget exhausted.
6. Compare against random edge selection at each budget.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sys
from pathlib import Path

if __package__ in {None, ""}:
	project_root = Path(__file__).resolve().parents[2]
	if str(project_root) not in sys.path:
		sys.path.insert(0, str(project_root))

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import (
	PriorKnowledgeSet,
	PriorStatement,
)
from src.models.ges import run_ges
from src.models.result import AlgorithmResult
from src.models.soft_prior_ges import run_soft_prior_ges
from src.utils.metrics import compute_structural_metrics


def bootstrap_edge_uncertainty(
	dataset: SyntheticDataset,
	n_bootstraps: int = 50,
	seed: int = 0,
) -> dict[tuple[int, int], float]:
	"""Estimate edge uncertainty via GES on bootstrapped data.

	For each directed edge (i, j) with i != j, runs GES on *n_bootstraps*
	resamples of the data and returns the uncertainty score.

	Parameters
	----------
	dataset:
		Original dataset (used for its true adjacency shape and node names).
	n_bootstraps:
		Number of bootstrap resamples.
	seed:
		RNG seed for reproducibility.

	Returns
	-------
	dict
		{(i, j): uncertainty} for all i != j.  Uncertainty ∈ [0, 1] where
		1 = maximally uncertain (50/50 split) and 0 = unanimous.
	"""
	d = dataset.adjacency.shape[0]
	n = dataset.data.shape[0]
	rng = np.random.default_rng(seed)

	# Count how often each edge appears across bootstraps.
	counts = np.zeros((d, d), dtype=int)

	for b in range(n_bootstraps):
		idx = rng.integers(0, n, size=n)
		boot_data = dataset.data.iloc[idx].reset_index(drop=True)
		boot_dataset = SyntheticDataset(
			data=boot_data,
			adjacency=dataset.adjacency,
			node_names=dataset.node_names,
		)
		result = run_ges(boot_dataset)
		counts += result.estimated_adjacency

	freqs = counts.astype(float) / n_bootstraps
	uncertainties: dict[tuple[int, int], float] = {}
	for i in range(d):
		for j in range(d):
			if i == j:
				continue
			f = freqs[i, j]
			uncertainties[(i, j)] = float(1.0 - abs(2.0 * f - 1.0))

	return uncertainties


def select_next_edge(
	uncertainties: dict[tuple[int, int], float],
	labeled_edges: set[tuple[int, int]] | None = None,
) -> tuple[int, int]:
	"""Select the unlabeled edge with highest uncertainty.

	Parameters
	----------
	uncertainties:
		Edge uncertainty scores from ``bootstrap_edge_uncertainty``.
	labeled_edges:
		Set of edges already labeled.  Edges in this set are excluded
		from selection.  ``None`` means no edges have been labeled yet.

	Returns
	-------
	tuple of (i, j)
		The most uncertain unlabeled directed edge.
	"""
	if labeled_edges is None:
		labeled_edges = set()

	best_edge: tuple[int, int] | None = None
	best_unc = -1.0
	for edge, unc in uncertainties.items():
		if edge in labeled_edges:
			continue
		if unc > best_unc:
			best_unc = unc
			best_edge = edge

	if best_edge is None:
		msg = "No unlabeled edges remaining."
		raise ValueError(msg)
	return best_edge


def simulate_expert_label(
	ground_truth_adj: np.ndarray,
	edge: tuple[int, int],
	confidence: float = 1.0,
) -> PriorStatement:
	"""Simulate an oracle expert providing the correct label for an edge.

	Parameters
	----------
	ground_truth_adj:
		True adjacency matrix.
	edge:
		(i, j) pair to label.
	confidence:
		Confidence weight for the generated prior statement.

	Returns
	-------
	PriorStatement
		Correct prior statement for the given edge.
	"""
	i, j = edge
	edge_present = bool(ground_truth_adj[i, j])
	return PriorStatement(
		i=i, j=j, edge_present=edge_present,
		confidence=confidence,
	)


def build_priors_from_statements(
	statements: list[PriorStatement],
	n_nodes: int,
) -> PriorKnowledgeSet:
	"""Build a PriorKnowledgeSet from a list of PriorStatements."""
	return PriorKnowledgeSet(
		statements=statements,
		n_nodes=n_nodes,
		error_rate=0.0,
		coverage=len(statements) / (n_nodes * (n_nodes - 1)),
		prior_mode="adjacency",
	)


def run_active_learning(
	dataset: SyntheticDataset,
	ground_truth_adj: np.ndarray,
	budget: int,
	n_bootstraps: int = 50,
	prior_confidence: float = 1.0,
	seed: int = 0,
) -> list[dict]:
	"""Run an active learning trajectory: iteratively label the most
	uncertain edge, then re-run SoftPriorGES and record metrics.

	Returns a list of dicts, one per budget step, with keys:
	``budget``, ``adj_f1``, ``ori_f1``, ``shd``, ``edge`` (the edge
	labeled at this step).
	"""
	d = dataset.adjacency.shape[0]
	rng = np.random.default_rng(seed)

	statements: list[PriorStatement] = []
	labeled_edges: set[tuple[int, int]] = set()
	records: list[dict] = []

	for step in range(budget):
		# Estimate uncertainties with current priors
		uncertainties = bootstrap_edge_uncertainty(
			dataset, n_bootstraps=n_bootstraps, seed=rng.integers(0, 2**31),
		)

		# Select most uncertain unlabeled edge
		edge = select_next_edge(uncertainties, labeled_edges)
		labeled_edges.add(edge)

		# Label it from ground truth
		stmt = simulate_expert_label(ground_truth_adj, edge, confidence=prior_confidence)
		statements.append(stmt)

		# Run SoftPriorGES with accumulated priors
		priors = build_priors_from_statements(statements, n_nodes=d)
		result = run_soft_prior_ges(dataset, priors, prior_scale=1.0)

		metrics = compute_structural_metrics(ground_truth_adj, result.estimated_adjacency)

		records.append({
			"budget": step + 1,
			"adj_f1": metrics.adjacency_f1,
			"ori_f1": metrics.orientation_f1,
			"shd": metrics.shd,
			"edge": f"({edge[0]},{edge[1]})",
			"true_present": bool(ground_truth_adj[edge[0], edge[1]]),
		})

	return records


def run_random_baseline(
	dataset: SyntheticDataset,
	ground_truth_adj: np.ndarray,
	budget: int,
	prior_confidence: float = 1.0,
	seed: int = 0,
) -> list[dict]:
	"""Random edge selection baseline; same interface as
	``run_active_learning``.
	"""
	d = dataset.adjacency.shape[0]
	rng = np.random.default_rng(seed)

	all_edges = [(i, j) for i in range(d) for j in range(d) if i != j]
	rng.shuffle(all_edges)
	selected = all_edges[:budget]

	statements: list[PriorStatement] = []
	records: list[dict] = []

	for step, edge in enumerate(selected):
		stmt = simulate_expert_label(ground_truth_adj, edge, confidence=prior_confidence)
		statements.append(stmt)

		priors = build_priors_from_statements(statements, n_nodes=d)
		result = run_soft_prior_ges(dataset, priors, prior_scale=1.0)

		metrics = compute_structural_metrics(ground_truth_adj, result.estimated_adjacency)

		records.append({
			"budget": step + 1,
			"adj_f1": metrics.adjacency_f1,
			"ori_f1": metrics.orientation_f1,
			"shd": metrics.shd,
			"edge": f"({edge[0]},{edge[1]})",
			"true_present": bool(ground_truth_adj[edge[0], edge[1]]),
		})

	return records
