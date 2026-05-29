"""Tests for structural accuracy metrics."""

import numpy as np
import pytest

from src.utils.metrics import (
	StructuralMetrics,
	adjacency_metrics,
	compute_structural_metrics,
	orientation_metrics,
	structural_hamming_distance,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _adj(*rows):
	"""Build a square binary adjacency matrix from row tuples."""
	return np.array(rows, dtype=int)


# ---------------------------------------------------------------------------
# SHD
# ---------------------------------------------------------------------------

def test_shd_identical_graphs_is_zero():
	adj = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	assert structural_hamming_distance(adj, adj) == 0


def test_shd_empty_vs_empty_is_zero():
	adj = np.zeros((4, 4), dtype=int)
	assert structural_hamming_distance(adj, adj) == 0


def test_shd_one_missing_edge():
	true = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	est  = _adj([0, 0, 0], [0, 0, 1], [0, 0, 0])  # missing 0→1
	assert structural_hamming_distance(true, est) == 1


def test_shd_one_extra_edge():
	true = _adj([0, 0, 0], [0, 0, 1], [0, 0, 0])
	est  = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])  # extra 0→1
	assert structural_hamming_distance(true, est) == 1


def test_shd_one_reversed_edge():
	true = _adj([0, 1, 0], [0, 0, 0], [0, 0, 0])
	est  = _adj([0, 0, 0], [1, 0, 0], [0, 0, 0])  # reversed 0→1 to 1→0
	assert structural_hamming_distance(true, est) == 1


def test_shd_mismatched_shapes_raises():
	with pytest.raises(ValueError):
		structural_hamming_distance(np.zeros((3, 3)), np.zeros((4, 4)))


# ---------------------------------------------------------------------------
# Adjacency metrics
# ---------------------------------------------------------------------------

def test_adjacency_metrics_perfect_recovery():
	adj = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	p, r, f1 = adjacency_metrics(adj, adj)
	assert p == pytest.approx(1.0)
	assert r == pytest.approx(1.0)
	assert f1 == pytest.approx(1.0)


def test_adjacency_metrics_empty_estimate_zero_precision():
	true = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	est  = np.zeros((3, 3), dtype=int)
	p, r, f1 = adjacency_metrics(true, est)
	assert p == pytest.approx(0.0)
	assert r == pytest.approx(0.0)


def test_adjacency_metrics_ignores_direction():
	# true: 0→1; est: 1→0 — skeleton match, so adjacency TP=1
	true = _adj([0, 1, 0], [0, 0, 0], [0, 0, 0])
	est  = _adj([0, 0, 0], [1, 0, 0], [0, 0, 0])
	p, r, f1 = adjacency_metrics(true, est)
	assert p == pytest.approx(1.0)
	assert r == pytest.approx(1.0)


def test_adjacency_f1_between_zero_and_one():
	true = _adj([0, 1, 1], [0, 0, 1], [0, 0, 0])
	est  = _adj([0, 1, 0], [0, 0, 0], [1, 0, 0])
	_, _, f1 = adjacency_metrics(true, est)
	assert 0.0 <= f1 <= 1.0


# ---------------------------------------------------------------------------
# Orientation metrics
# ---------------------------------------------------------------------------

def test_orientation_metrics_perfect_recovery():
	adj = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	p, r, f1 = orientation_metrics(adj, adj)
	assert p == pytest.approx(1.0)
	assert r == pytest.approx(1.0)
	assert f1 == pytest.approx(1.0)


def test_orientation_metrics_all_reversed():
	true = _adj([0, 1, 0], [0, 0, 0], [0, 0, 0])
	est  = _adj([0, 0, 0], [1, 0, 0], [0, 0, 0])
	p, r, f1 = orientation_metrics(true, est)
	# 0 TP: edge is in wrong direction
	assert p == pytest.approx(0.0)
	assert r == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_structural_metrics (unified)
# ---------------------------------------------------------------------------

def test_compute_structural_metrics_returns_dataclass():
	adj = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	m = compute_structural_metrics(adj, adj)
	assert isinstance(m, StructuralMetrics)


def test_compute_structural_metrics_perfect():
	adj = _adj([0, 1, 0], [0, 0, 1], [0, 0, 0])
	m = compute_structural_metrics(adj, adj)
	assert m.shd == 0
	assert m.adjacency_f1 == pytest.approx(1.0)
	assert m.orientation_f1 == pytest.approx(1.0)
	assert m.n_true_edges == 2
	assert m.n_estimated_edges == 2


def test_compute_structural_metrics_empty_graphs():
	adj = np.zeros((4, 4), dtype=int)
	m = compute_structural_metrics(adj, adj)
	assert m.shd == 0
	assert m.adjacency_f1 == pytest.approx(0.0)  # no edges → undefined → 0
