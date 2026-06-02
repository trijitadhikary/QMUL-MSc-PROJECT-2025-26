"""Tests for the prior knowledge generator."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data
from src.generators.prior_knowledge import (
	PriorKnowledgeSet,
	PriorStatement,
	generate_prior_knowledge,
)


@pytest.fixture
def small_adj():
	# Simple 4-node DAG: 0→1, 0→2, 1→3
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	adj[0, 2] = 1
	adj[1, 3] = 1
	return adj


def test_generate_prior_knowledge_returns_correct_type(small_adj):
	pks = generate_prior_knowledge(small_adj)
	assert isinstance(pks, PriorKnowledgeSet)
	assert all(isinstance(s, PriorStatement) for s in pks.statements)


def test_full_coverage_produces_all_pairs(small_adj):
	n = small_adj.shape[0]
	pks = generate_prior_knowledge(small_adj, coverage=1.0, include_absent_edges=True)
	assert len(pks.statements) == n * (n - 1)


def test_coverage_respected(small_adj):
	n = small_adj.shape[0]
	total = n * (n - 1)
	pks = generate_prior_knowledge(small_adj, coverage=0.5, seed=0)
	# Allow ±1 for rounding
	assert abs(len(pks.statements) - round(0.5 * total)) <= 1


def test_zero_error_rate_statements_match_truth(small_adj):
	pks = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	for s in pks.statements:
		assert s.edge_present == bool(small_adj[s.i, s.j])


def test_error_rate_flips_correct_fraction(small_adj):
	error_rate = 0.5
	pks = generate_prior_knowledge(
		small_adj, coverage=1.0, error_rate=error_rate, seed=0
	)
	n_wrong = sum(
		s.edge_present != bool(small_adj[s.i, s.j]) for s in pks.statements
	)
	total = len(pks.statements)
	# Expect roughly 50% errors (allow 10% tolerance)
	assert abs(n_wrong / total - error_rate) < 0.15


def test_fixed_confidence_all_same(small_adj):
	pks = generate_prior_knowledge(small_adj, confidence_scheme="fixed", fixed_confidence=0.7)
	assert all(abs(s.confidence - 0.7) < 1e-9 for s in pks.statements)


def test_tiered_confidence_values_in_set(small_adj):
	valid = {0.3, 0.6, 0.9}
	pks = generate_prior_knowledge(small_adj, confidence_scheme="tiered")
	for s in pks.statements:
		assert s.confidence in valid


def test_uniform_random_confidence_in_range(small_adj):
	pks = generate_prior_knowledge(small_adj, confidence_scheme="uniform_random")
	for s in pks.statements:
		assert 0.1 <= s.confidence <= 1.0


def test_confidence_matrix_shape(small_adj):
	pks = generate_prior_knowledge(small_adj)
	mat = pks.as_confidence_matrix()
	assert mat.shape == small_adj.shape


def test_confidence_matrix_sign_convention(small_adj):
	pks = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	mat = pks.as_confidence_matrix()
	for i in range(small_adj.shape[0]):
		for j in range(small_adj.shape[0]):
			if i == j:
				continue
			if small_adj[i, j] == 1:
				assert mat[i, j] > 0
			else:
				assert mat[i, j] < 0


def test_no_self_loops_in_statements(small_adj):
	pks = generate_prior_knowledge(small_adj)
	for s in pks.statements:
		assert s.i != s.j


def test_invalid_coverage_raises(small_adj):
	with pytest.raises(ValueError, match="coverage"):
		generate_prior_knowledge(small_adj, coverage=0.0)


def test_invalid_error_rate_raises(small_adj):
	with pytest.raises(ValueError, match="error_rate"):
		generate_prior_knowledge(small_adj, error_rate=1.0)


def test_non_square_adjacency_raises():
	with pytest.raises(ValueError, match="square"):
		generate_prior_knowledge(np.zeros((3, 4), dtype=int))


# ---------------------------------------------------------------------------
# Orientation mode
# ---------------------------------------------------------------------------

def test_orientation_mode_returns_correct_type(small_adj):
	pks = generate_prior_knowledge(small_adj, prior_mode="orientation")
	assert isinstance(pks, PriorKnowledgeSet)
	assert pks.prior_mode == "orientation"


def test_orientation_mode_paired_statements(small_adj):
	"""Each true edge yields exactly one present and one absent statement."""
	pks = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0)
	n_true = int(small_adj.sum())
	assert len(pks.statements) == 2 * n_true


def test_orientation_mode_correct_directions(small_adj):
	"""For each true edge i→j: (i,j,present) and (j,i,absent)."""
	pks = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0)
	for s in pks.statements:
		if s.edge_present:
			assert small_adj[s.i, s.j] == 1, f"Present statement {s.i}→{s.j} does not match true edge"
		else:
			assert small_adj[s.i, s.j] == 0, f"Absent statement {s.i}→{s.j} contradicts true edge"
			# The reverse direction of an absent statement must be a true edge
			assert small_adj[s.j, s.i] == 1, f"Absent statement {s.i}→{s.j} has no true edge in reverse"


def test_orientation_mode_coverage_respected(small_adj):
	n_true = int(small_adj.sum())
	pks = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=0.5, seed=0)
	# Each selected true edge yields 2 statements
	expected_pairs = max(1, round(0.5 * n_true))
	assert len(pks.statements) == 2 * expected_pairs


def test_orientation_mode_fixed_confidence(small_adj):
	pks = generate_prior_knowledge(
		small_adj, prior_mode="orientation", coverage=1.0,
		confidence_scheme="fixed", fixed_confidence=0.8,
	)
	assert all(abs(s.confidence - 0.8) < 1e-9 for s in pks.statements)


def test_orientation_mode_zero_edges_produces_empty():
	adj = np.zeros((3, 3), dtype=int)
	pks = generate_prior_knowledge(adj, prior_mode="orientation", coverage=1.0)
	assert len(pks.statements) == 0
	assert pks.coverage == 0.0


def test_orientation_mode_error_rate_flips_some(small_adj):
	"""With high error_rate, some statements should disagree with truth."""
	pks = generate_prior_knowledge(
		small_adj, prior_mode="orientation", coverage=1.0,
		error_rate=0.5, seed=0,
	)
	n_wrong = sum(
		s.edge_present != bool(small_adj[s.i, s.j]) for s in pks.statements
	)
	# With 50% error rate and 2*n statements, expect roughly half wrong (allow tolerance)
	assert abs(n_wrong / len(pks.statements) - 0.5) < 0.3


def test_orientation_mode_confidence_matrix(small_adj):
	pks = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0)
	mat = pks.as_confidence_matrix()
	n = small_adj.shape[0]
	assert mat.shape == (n, n)
	for i in range(n):
		for j in range(n):
			if i == j:
				continue
			if small_adj[i, j] == 1:
				assert mat[i, j] > 0, f"True edge {i}→{j} should have positive confidence"
				assert mat[j, i] < 0, f"Reverse {j}→{i} should have negative confidence"


def test_invalid_prior_mode_raises(small_adj):
	with pytest.raises(ValueError, match="prior_mode"):
		generate_prior_knowledge(small_adj, prior_mode="invalid")
