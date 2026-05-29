"""Structural accuracy metrics for causal discovery evaluation.

All metrics compare a binary estimated adjacency matrix against the
ground-truth adjacency matrix.  Two evaluation levels are supported:

* **Adjacency** — ignores edge direction; only asks whether a (undirected)
  edge between two nodes is present or absent.
* **Orientation** — among edges that are correctly identified in the
  adjacency skeleton, checks whether the direction is also correct.

The primary metrics are:

* Structural Hamming Distance (SHD)
* Precision, Recall, F1  (adjacency and orientation)

All functions accept plain NumPy arrays so they work with any algorithm
that returns an adjacency matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StructuralMetrics:
	"""All structural accuracy metrics for one (true, estimated) pair.

	Attributes
	----------
	shd:
		Structural Hamming Distance — number of edge insertions, deletions,
		and reversals needed to turn the estimated graph into the true graph.
	adjacency_precision:
		TP / (TP + FP) over undirected skeleton edges.
	adjacency_recall:
		TP / (TP + FN) over undirected skeleton edges.
	adjacency_f1:
		Harmonic mean of adjacency precision and recall.
	orientation_precision:
		Among directed edges in the estimate that match the skeleton, fraction
		whose direction also matches the truth.
	orientation_recall:
		Among true directed edges, fraction whose direction is correctly
		recovered in the estimate.
	orientation_f1:
		Harmonic mean of orientation precision and recall.
	n_true_edges:
		Number of edges in the ground-truth graph.
	n_estimated_edges:
		Number of edges in the estimated graph.
	"""
	shd: int
	adjacency_precision: float
	adjacency_recall: float
	adjacency_f1: float
	orientation_precision: float
	orientation_recall: float
	orientation_f1: float
	n_true_edges: int
	n_estimated_edges: int


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate(true_adj: np.ndarray, est_adj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	true_adj = np.asarray(true_adj, dtype=int)
	est_adj = np.asarray(est_adj, dtype=int)
	if true_adj.ndim != 2 or true_adj.shape[0] != true_adj.shape[1]:
		raise ValueError("true_adj must be a square 2-D array.")
	if est_adj.shape != true_adj.shape:
		raise ValueError("est_adj must have the same shape as true_adj.")
	return true_adj, est_adj


def _skeleton(adj: np.ndarray) -> np.ndarray:
	"""Symmetric binary matrix: 1 if an edge exists in either direction."""
	return ((adj + adj.T) > 0).astype(int)


def _f1(precision: float, recall: float) -> float:
	denom = precision + recall
	return 0.0 if denom == 0.0 else 2.0 * precision * recall / denom


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def structural_hamming_distance(
	true_adj: np.ndarray,
	est_adj: np.ndarray,
) -> int:
	"""Compute the Structural Hamming Distance (SHD).

	SHD counts three types of errors:

	1. **Missing edges** — in truth but absent from estimate.
	2. **Extra edges**   — in estimate but absent from truth.
	3. **Reversed edges** — present in both but with opposite direction.

	Parameters
	----------
	true_adj:
		Ground-truth binary adjacency matrix (n × n).
	est_adj:
		Estimated binary adjacency matrix (n × n).

	Returns
	-------
	int
		SHD value (lower is better; 0 = perfect recovery).
	"""
	true_adj, est_adj = _validate(true_adj, est_adj)
	n = true_adj.shape[0]
	shd = 0
	for i in range(n):
		for j in range(i + 1, n):
			true_fwd = true_adj[i, j]
			true_bwd = true_adj[j, i]
			est_fwd = est_adj[i, j]
			est_bwd = est_adj[j, i]

			true_has_edge = bool(true_fwd or true_bwd)
			est_has_edge = bool(est_fwd or est_bwd)

			if not true_has_edge and not est_has_edge:
				continue
			if true_has_edge != est_has_edge:
				shd += 1  # missing or extra edge
			elif (true_fwd != est_fwd) or (true_bwd != est_bwd):
				shd += 1  # reversed or mis-oriented
	return shd


def adjacency_metrics(
	true_adj: np.ndarray,
	est_adj: np.ndarray,
) -> tuple[float, float, float]:
	"""Precision, recall, and F1 for the undirected skeleton.

	Parameters
	----------
	true_adj:
		Ground-truth binary adjacency matrix.
	est_adj:
		Estimated binary adjacency matrix.

	Returns
	-------
	tuple[float, float, float]
		(precision, recall, f1) — all in [0, 1].
	"""
	true_adj, est_adj = _validate(true_adj, est_adj)
	true_skel = _skeleton(true_adj)
	est_skel = _skeleton(est_adj)

	# Use upper triangle only to avoid double-counting undirected edges.
	n = true_adj.shape[0]
	idx = np.triu_indices(n, k=1)
	true_flat = true_skel[idx]
	est_flat = est_skel[idx]

	tp = int(np.sum((true_flat == 1) & (est_flat == 1)))
	fp = int(np.sum((true_flat == 0) & (est_flat == 1)))
	fn = int(np.sum((true_flat == 1) & (est_flat == 0)))

	precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
	recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
	f1 = _f1(precision, recall)
	return precision, recall, f1


def orientation_metrics(
	true_adj: np.ndarray,
	est_adj: np.ndarray,
) -> tuple[float, float, float]:
	"""Precision, recall, and F1 for edge orientation.

	Only edges that exist in the true skeleton are considered; extra edges
	in the estimate are excluded from this computation.

	Parameters
	----------
	true_adj:
		Ground-truth binary adjacency matrix.
	est_adj:
		Estimated binary adjacency matrix.

	Returns
	-------
	tuple[float, float, float]
		(precision, recall, f1) — all in [0, 1].
	"""
	true_adj, est_adj = _validate(true_adj, est_adj)
	n = true_adj.shape[0]

	# True positives for orientation: edge i→j is in truth AND in estimate.
	# Consider all ordered pairs (i, j) where i ≠ j.
	tp = 0
	fp = 0
	fn = 0
	for i in range(n):
		for j in range(n):
			if i == j:
				continue
			in_true = bool(true_adj[i, j])
			in_est = bool(est_adj[i, j])
			if in_true and in_est:
				tp += 1
			elif not in_true and in_est:
				fp += 1
			elif in_true and not in_est:
				fn += 1

	precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
	recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
	f1 = _f1(precision, recall)
	return precision, recall, f1


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def compute_structural_metrics(
	true_adj: np.ndarray,
	est_adj: np.ndarray,
) -> StructuralMetrics:
	"""Compute all structural accuracy metrics in one call.

	Parameters
	----------
	true_adj:
		Ground-truth binary adjacency matrix (n × n).  Entry [i, j] = 1
		means there is a directed edge i → j.
	est_adj:
		Estimated binary adjacency matrix with the same shape.

	Returns
	-------
	StructuralMetrics
		Dataclass containing SHD, adjacency P/R/F1, and orientation P/R/F1.

	Examples
	--------
	>>> import numpy as np
	>>> from src.utils.metrics import compute_structural_metrics
	>>> true = np.array([[0,1,0],[0,0,1],[0,0,0]])
	>>> est  = np.array([[0,1,1],[0,0,0],[0,0,0]])
	>>> m = compute_structural_metrics(true, est)
	>>> m.shd
	2
	"""
	true_adj, est_adj = _validate(true_adj, est_adj)

	shd = structural_hamming_distance(true_adj, est_adj)
	adj_p, adj_r, adj_f1 = adjacency_metrics(true_adj, est_adj)
	ori_p, ori_r, ori_f1 = orientation_metrics(true_adj, est_adj)

	return StructuralMetrics(
		shd=shd,
		adjacency_precision=adj_p,
		adjacency_recall=adj_r,
		adjacency_f1=adj_f1,
		orientation_precision=ori_p,
		orientation_recall=ori_r,
		orientation_f1=ori_f1,
		n_true_edges=int(true_adj.sum()),
		n_estimated_edges=int(est_adj.sum()),
	)
