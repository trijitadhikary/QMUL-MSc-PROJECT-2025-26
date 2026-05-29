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
