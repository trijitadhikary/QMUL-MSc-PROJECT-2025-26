"""Tests for the prior knowledge generator."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data
from src.generators.prior_knowledge import (
	PriorKnowledgeSet,
	PriorStatement,
	generate_prior_knowledge,
	update_prior_confidences,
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
		# adjacency is [child, parent]; statement i->j corresponds to adj[j, i]
		assert s.edge_present == bool(small_adj[s.j, s.i])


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
			# adjacency is [child, parent]; confidence matrix is [parent, child]
			if small_adj[j, i] == 1:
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
			assert small_adj[s.j, s.i] == 1, f"Present statement {s.i}→{s.j} does not match true edge"
		else:
			assert small_adj[s.j, s.i] == 0, f"Absent statement {s.i}→{s.j} contradicts true edge"
			# The reverse direction of an absent statement must be a true edge
			assert small_adj[s.i, s.j] == 1, f"Absent statement {s.i}→{s.j} has no true edge in reverse"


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
				# adj[i, j]=1 means j -> i, so the positive entry is mat[j, i]
				assert mat[j, i] > 0, f"True edge {j}→{i} should have positive confidence"
				assert mat[i, j] < 0, f"Reverse {i}→{j} should have negative confidence"


def test_invalid_prior_mode_raises(small_adj):
	with pytest.raises(ValueError, match="prior_mode"):
		generate_prior_knowledge(small_adj, prior_mode="invalid")


# ---------------------------------------------------------------------------
# Bayesian confidence updating
# ---------------------------------------------------------------------------

def test_update_prior_confidences_present_agreement_binary(small_adj):
	"""Present-edge prior should increase with binary mode when |W| > threshold."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.zeros((4, 4), dtype=float)
	for s in priors.statements:
		if s.edge_present:
			W[s.i, s.j] = 0.5
	updated = update_prior_confidences(priors, W, eta=0.5, agreement_mode="binary", agreement_threshold=0.1)
	for s_old, s_new in zip(priors.statements, updated.statements):
		if s_old.edge_present:
			assert s_new.confidence > s_old.confidence, \
				f"Present edge ({s_old.i},{s_old.j}) confidence should increase"


def test_update_prior_confidences_present_disagreement_binary(small_adj):
	"""Present-edge prior should decrease with binary mode when |W| < threshold."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.zeros((4, 4), dtype=float)
	updated = update_prior_confidences(priors, W, eta=0.5, agreement_mode="binary")
	for s_old, s_new in zip(priors.statements, updated.statements):
		if s_old.edge_present:
			assert s_new.confidence < s_old.confidence, \
				f"Present edge ({s_old.i},{s_old.j}) confidence should decrease"


def test_update_prior_confidences_absent_agreement_binary(small_adj):
	"""Absent-edge prior should increase with binary mode when |W| < threshold."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.zeros((4, 4), dtype=float)
	updated = update_prior_confidences(priors, W, eta=0.5, agreement_mode="binary")
	for s_old, s_new in zip(priors.statements, updated.statements):
		if not s_old.edge_present:
			assert s_new.confidence > s_old.confidence, \
				f"Absent edge ({s_old.i},{s_old.j}) confidence should increase"


def test_update_prior_confidences_absent_disagreement_binary(small_adj):
	"""Absent-edge prior should decrease with binary mode when |W| > threshold."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.ones((4, 4), dtype=float) * 0.5
	np.fill_diagonal(W, 0.0)
	updated = update_prior_confidences(priors, W, eta=0.5, agreement_mode="binary")
	for s_old, s_new in zip(priors.statements, updated.statements):
		if not s_old.edge_present:
			assert s_new.confidence < s_old.confidence, \
				f"Absent edge ({s_old.i},{s_old.j}) confidence should decrease"


def test_update_prior_confidences_continuous_present_above_absent(small_adj):
	"""Continuous mode: present-edge priors with largest |W| get highest agreement.

	Build W where one present edge has large weight and all others are near zero.
	The large-weight present edge's confidence should increase the most.
	"""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.zeros((4, 4), dtype=float)
	# Give one present edge a large weight
	present_stmts = [s for s in priors.statements if s.edge_present]
	target = present_stmts[0]
	W[target.i, target.j] = 1.0
	updated = update_prior_confidences(priors, W, eta=1.0, agreement_mode="continuous")

	for s_old, s_new in zip(priors.statements, updated.statements):
		if s_old.edge_present and s_old.i == target.i and s_old.j == target.j:
			assert s_new.confidence > s_old.confidence, "Strong present edge should increase"
		elif s_old.edge_present:
			# Present edges with zero weight get agreement=0
			assert s_new.confidence < s_old.confidence, "Weak present edge should decrease"


def test_update_prior_confidences_continuous_differential(small_adj):
	"""Continuous mode: edges with stronger |W| get higher present-agreement.

	Set one present edge to 0.8, others to 0.2. The strong edge's confidence
	should increase more (or decrease less) than the weaker present edges.
	"""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.ones((4, 4), dtype=float) * 0.2
	np.fill_diagonal(W, 0.0)
	present_stmts = [s for s in priors.statements if s.edge_present]
	target = present_stmts[0]
	W[target.i, target.j] = 0.8

	updated = update_prior_confidences(priors, W, eta=1.0, agreement_mode="continuous")
	# max_w = 0.8
	# Strong present: norm=1.0, agreement=1.0 → λ_new = 0.9 * exp(1*0.5) ≈ 1.0
	# Weak present:  norm=0.25, agreement=0.25 → λ_new = 0.9 * exp(1*-0.25) ≈ 0.70

	target_conf = None
	weak_confs = []
	for s_old, s_new in zip(priors.statements, updated.statements):
		if s_old.edge_present and s_old.i == target.i and s_old.j == target.j:
			target_conf = s_new.confidence
		elif s_old.edge_present:
			weak_confs.append(s_new.confidence)

	assert target_conf is not None and len(weak_confs) > 0
	assert target_conf > max(weak_confs), \
		"Strong present edge should have highest confidence among present edges"


def test_update_prior_confidences_eta_zero_returns_same(small_adj):
	"""eta=0 should leave all confidences unchanged."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	W = np.random.default_rng(0).normal(0, 1, (4, 4))
	np.fill_diagonal(W, 0.0)
	updated = update_prior_confidences(priors, W, eta=0.0)
	for s_old, s_new in zip(priors.statements, updated.statements):
		assert abs(s_new.confidence - s_old.confidence) < 1e-12


def test_update_prior_confidences_clamps_to_bounds(small_adj):
	"""Confidence should be clamped to [confidence_min, confidence_max]."""
	priors = generate_prior_knowledge(small_adj, coverage=1.0, error_rate=0.0)
	# Use very large eta and agreement to drive past bounds
	W = np.ones((4, 4), dtype=float)
	np.fill_diagonal(W, 0.0)
	updated = update_prior_confidences(
		priors, W, eta=10.0, agreement_threshold=0.1,
		confidence_min=0.1, confidence_max=0.9,
	)
	for s_new in updated.statements:
		assert 0.1 <= s_new.confidence <= 0.9 + 1e-12
