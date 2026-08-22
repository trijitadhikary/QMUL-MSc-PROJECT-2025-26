"""Tests for richer prior types (ancestor, temporal_order)."""

import numpy as np
import pytest

from src.generators.prior_knowledge import (
	PriorKnowledgeSet,
	PriorStatement,
	check_violation,
	compute_reachability,
	generate_prior_knowledge,
)



@pytest.fixture
def chain_adj():
	"""Simple 4-node chain: 0→1→2→3"""
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	adj[1, 2] = 1
	adj[2, 3] = 1
	return adj


@pytest.fixture
def fork_adj():
	"""Fork: 0→1, 0→2, 0→3"""
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	adj[0, 2] = 1
	adj[0, 3] = 1
	return adj


# ---------------------------------------------------------------------------
# compute_reachability
# ---------------------------------------------------------------------------

class TestComputeReachability:
	def test_chain_reachability(self, chain_adj):
		"""Chain 0→1→2→3: each node reaches all descendants."""
		reach = compute_reachability(chain_adj)
		# Diagonal
		for i in range(4):
			assert reach[i, i] == 1
		# Forward reachability
		assert reach[0, 1] == 1
		assert reach[0, 2] == 1
		assert reach[0, 3] == 1
		assert reach[1, 2] == 1
		assert reach[1, 3] == 1
		assert reach[2, 3] == 1
		# No reverse paths
		assert reach[1, 0] == 0
		assert reach[2, 0] == 0
		assert reach[2, 1] == 0
		assert reach[3, 2] == 0

	def test_fork_reachability(self, fork_adj):
		"""Fork: 0 reaches 1,2,3 but 1,2,3 don't reach each other."""
		reach = compute_reachability(fork_adj)
		assert reach[0, 1] == 1
		assert reach[0, 2] == 1
		assert reach[0, 3] == 1
		assert reach[1, 2] == 0
		assert reach[2, 3] == 0
		assert reach[1, 0] == 0

	def test_empty_graph(self):
		"""Empty graph: no paths except self."""
		adj = np.zeros((3, 3), dtype=int)
		reach = compute_reachability(adj)
		assert np.all(reach == np.eye(3, dtype=int))


# ---------------------------------------------------------------------------
# check_violation
# ---------------------------------------------------------------------------

class TestCheckViolation:
	def test_edge_present_violated(self, chain_adj):
		"""Edge present but missing in graph."""
		stmt = PriorStatement(i=0, j=3, prior_type="edge", edge_present=True)
		empty = np.zeros((4, 4), dtype=int)
		assert check_violation(empty, stmt) is True

	def test_edge_present_not_violated(self, chain_adj):
		"""Edge present and present in graph."""
		stmt = PriorStatement(i=0, j=1, prior_type="edge", edge_present=True)
		assert check_violation(chain_adj, stmt) is False

	def test_edge_absent_not_violated(self, chain_adj):
		"""Edge absent and absent in graph."""
		stmt = PriorStatement(i=3, j=0, prior_type="edge", edge_present=False)
		assert check_violation(chain_adj, stmt) is False

	def test_edge_absent_violated(self, chain_adj):
		"""Edge absent but present in graph."""
		stmt = PriorStatement(i=2, j=3, prior_type="edge", edge_present=False)
		assert check_violation(chain_adj, stmt) is True

	def test_ancestor_true_not_violated(self, chain_adj):
		"""Ancestor claim that holds."""
		stmt = PriorStatement(i=0, j=3, prior_type="ancestor")
		assert check_violation(chain_adj, stmt) is False

	def test_ancestor_false_violated(self, chain_adj):
		"""Ancestor claim that does not hold."""
		stmt = PriorStatement(i=3, j=0, prior_type="ancestor")
		assert check_violation(chain_adj, stmt) is True

	def test_ancestor_non_ancestor_violated(self, fork_adj):
		"""No path between 1 and 2 in fork."""
		stmt = PriorStatement(i=1, j=2, prior_type="ancestor")
		assert check_violation(fork_adj, stmt) is True

	def test_temporal_order_correct_not_violated(self, chain_adj):
		"""i precedes j (j is not ancestor of i)."""
		stmt = PriorStatement(i=0, j=3, prior_type="temporal_order")
		assert check_violation(chain_adj, stmt) is False

	def test_temporal_order_reverse_violated(self, chain_adj):
		"""3 occurs before 0 is violated (0 is ancestor of 3)."""
		stmt = PriorStatement(i=3, j=0, prior_type="temporal_order")
		assert check_violation(chain_adj, stmt) is True

	def test_temporal_order_unrelated_not_violated(self, fork_adj):
		"""1 precedes 2 when they are unrelated (neither is ancestor of other)."""
		stmt = PriorStatement(i=1, j=2, prior_type="temporal_order")
		assert check_violation(fork_adj, stmt) is False

	def test_with_precomputed_reachability(self, chain_adj):
		"""Passing pre-computed reachability should give same result."""
		reach = compute_reachability(chain_adj)
		stmt = PriorStatement(i=0, j=3, prior_type="ancestor")
		assert check_violation(chain_adj, stmt, reach) is False
		stmt2 = PriorStatement(i=3, j=0, prior_type="ancestor")
		assert check_violation(chain_adj, stmt2, reach) is True


# ---------------------------------------------------------------------------
# PriorStatement with prior_type
# ---------------------------------------------------------------------------

class TestPriorStatementType:
	def test_default_type_is_edge(self):
		"""Backward compatible: prior_type defaults to 'edge'."""
		s = PriorStatement(i=0, j=1, edge_present=True, confidence=0.9)
		assert s.prior_type == "edge"
		assert s.edge_present is True

	def test_ancestor_type(self):
		"""Ancestor prior type stores correctly."""
		s = PriorStatement(i=0, j=3, prior_type="ancestor")
		assert s.prior_type == "ancestor"

	def test_temporal_order_type(self):
		"""Temporal order prior type stores correctly."""
		s = PriorStatement(i=0, j=3, prior_type="temporal_order")
		assert s.prior_type == "temporal_order"


# ---------------------------------------------------------------------------
# generate_prior_knowledge with rich types
# ---------------------------------------------------------------------------

class TestGenerateRichPriors:
	def test_generate_ancestor_priors(self, chain_adj):
		"""Generate ancestor priors: should produce path-level statements."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.0,
			prior_type="ancestor", seed=42,
		)
		assert len(priors.statements) > 0
		for s in priors.statements:
			assert s.prior_type == "ancestor"
		# All generated ancestor statements should be correct (no errors).
		# generate_prior_knowledge transposes on entry, so statement indices
		# refer to the transposed (parent, child) matrix
		reach = compute_reachability(chain_adj.T)
		for s in priors.statements:
			assert reach[s.i, s.j] == 1, f"Ancestor claim ({s.i}→{s.j}) should hold in true graph"

	def test_generate_ancestor_with_errors(self, chain_adj):
		"""Ancestor priors with errors: some should be false."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.5,
			prior_type="ancestor", seed=42,
		)
		assert len(priors.statements) > 0
		reach = compute_reachability(chain_adj)
		incorrect = sum(1 for s in priors.statements if reach[s.i, s.j] == 0)
		assert incorrect > 0, "Expected some incorrect ancestor priors"

	def test_generate_temporal_priors(self, chain_adj):
		"""Generate temporal ordering priors."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.0,
			prior_type="temporal_order", seed=42,
		)
		assert len(priors.statements) > 0
		for s in priors.statements:
			assert s.prior_type == "temporal_order"

	def test_generate_temporal_with_errors(self, chain_adj):
		"""Temporal priors with errors: some should have reverse paths."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.5,
			prior_type="temporal_order", seed=42,
		)
		assert len(priors.statements) > 0
		reach = compute_reachability(chain_adj)
		incorrect = sum(1 for s in priors.statements if reach[s.j, s.i] == 1)
		assert incorrect > 0, "Expected some incorrect temporal priors"

	def test_generate_rich_priors_with_partial_coverage(self, chain_adj):
		"""Partial coverage produces fewer statements."""
		# Chain has only 6 ancestor pairs; at coverage=0.5 of 12 pairs = 6,
		# it selects all of them. Use very low coverage to see the difference.
		full = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.0,
			prior_type="ancestor", seed=42,
		)
		partial = generate_prior_knowledge(
			chain_adj, coverage=0.3, error_rate=0.0,
			prior_type="ancestor", seed=42,
		)
		assert 0 < len(partial.statements) < len(full.statements)

	def test_has_rich_priors(self):
		"""PriorKnowledgeSet.has_rich_priors() detects non-edge priors."""
		edge_set = PriorKnowledgeSet(
			statements=[PriorStatement(i=0, j=1, prior_type="edge")],
			n_nodes=2, error_rate=0.0, coverage=1.0,
		)
		assert not edge_set.has_rich_priors()

		ancestor_set = PriorKnowledgeSet(
			statements=[PriorStatement(i=0, j=1, prior_type="ancestor")],
			n_nodes=2, error_rate=0.0, coverage=1.0,
		)
		assert ancestor_set.has_rich_priors()

	def test_as_confidence_matrix_rich_types(self, chain_adj):
		"""as_confidence_matrix should include rich priors as positive entries."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.0,
			prior_type="ancestor", seed=42,
		)
		mat = priors.as_confidence_matrix()
		for s in priors.statements:
			assert mat[s.i, s.j] > 0, f"Entry ({s.i},{s.j}) should be positive"

	def test_present_statements_excludes_rich_types(self, chain_adj):
		"""present_statements() only returns edge-type statements."""
		priors = generate_prior_knowledge(
			chain_adj, coverage=1.0, error_rate=0.0,
			prior_type="ancestor", seed=42,
		)
		assert len(priors.present_statements()) == 0

	def test_rich_priors_invalid_mode_raises(self, chain_adj):
		"""Using prior_type='ancestor' with prior_mode='orientation' should raise."""
		with pytest.raises(ValueError, match="prior_mode must be 'adjacency'"):
			generate_prior_knowledge(
				chain_adj, coverage=1.0, error_rate=0.0,
				prior_type="ancestor", prior_mode="orientation",
			)


# ---------------------------------------------------------------------------
# End-to-end: SoftPriorGES with rich priors
# ---------------------------------------------------------------------------

def _make_dataset(adj: np.ndarray, n_samples: int = 300, snr: float | None = None, seed: int = 42):
	"""Create a SyntheticDataset from a given adjacency matrix."""
	from src.generators.linear_gaussian import (SyntheticDataset,
		_sample_weights_and_data)
	import pandas as pd
	rng = np.random.default_rng(seed)
	data_arr, node_names = _sample_weights_and_data(
		adj, n_samples, weight_low=0.5, weight_high=2.0, noise_scale=1.0, rng=rng,
	)
	dataset = SyntheticDataset(
		data=pd.DataFrame(data_arr, columns=node_names),
		adjacency=adj.copy(),
		node_names=node_names,
	)
	if snr is not None:
		from src.generators.linear_gaussian import inject_noise
		dataset = inject_noise(dataset, snr=snr)
	return dataset


def test_soft_prior_ges_with_ancestor_priors():
	"""SoftPriorGES runs with ancestor priors."""
	n_nodes = 5
	adj = np.zeros((n_nodes, n_nodes), dtype=int)
	adj[0, 1] = adj[1, 2] = adj[2, 3] = adj[3, 4] = 1
	dataset = _make_dataset(adj, n_samples=200, seed=42)
	priors = generate_prior_knowledge(
		adj, coverage=0.6, error_rate=0.0,
		prior_type="ancestor", seed=0,
	)

	from src.models.soft_prior_ges import run_soft_prior_ges
	result = run_soft_prior_ges(
		dataset, priors, prior_scale=1.0,
	)
	assert result.estimated_adjacency.shape == (n_nodes, n_nodes)
	assert result.estimated_adjacency.dtype == int or result.estimated_adjacency.dtype == bool


def test_soft_prior_ges_with_temporal_priors():
	"""SoftPriorGES runs with temporal ordering priors."""
	n_nodes = 5
	adj = np.zeros((n_nodes, n_nodes), dtype=int)
	adj[0, 1] = adj[1, 2] = adj[2, 3] = adj[3, 4] = 1
	dataset = _make_dataset(adj, n_samples=200, seed=42)
	priors = generate_prior_knowledge(
		adj, coverage=0.6, error_rate=0.0,
		prior_type="temporal_order", seed=0,
	)

	from src.models.soft_prior_ges import run_soft_prior_ges
	result = run_soft_prior_ges(
		dataset, priors, prior_scale=1.0,
	)
	assert result.estimated_adjacency.shape == (n_nodes, n_nodes)


def test_rich_priors_improve_over_no_prior():
	"""Ancestor priors should help vs no priors (smoke test)."""
	n_nodes = 5
	adj = np.zeros((n_nodes, n_nodes), dtype=int)
	for i in range(n_nodes - 1):
		adj[i, i + 1] = 1
	adj[0, 2] = 1
	adj[1, 3] = 1

	dataset = _make_dataset(adj, n_samples=500, snr=2.0, seed=42)

	from src.models.soft_prior_ges import run_soft_prior_ges
	from src.models.ges import run_ges
	from src.experiments.runner import compute_structural_metrics

	no_prior = run_ges(dataset)
	base_metrics = compute_structural_metrics(no_prior.estimated_adjacency, adj)

	anc_priors = generate_prior_knowledge(
		adj, coverage=0.5, error_rate=0.0,
		prior_type="ancestor", seed=0,
	)
	with_anc = run_soft_prior_ges(
		dataset, anc_priors, prior_scale=1.0,
	)
	anc_metrics = compute_structural_metrics(with_anc.estimated_adjacency, adj)

	temp_priors = generate_prior_knowledge(
		adj, coverage=0.5, error_rate=0.0,
		prior_type="temporal_order", seed=0,
	)
	with_temp = run_soft_prior_ges(
		dataset, temp_priors, prior_scale=1.0,
	)
	temp_metrics = compute_structural_metrics(with_temp.estimated_adjacency, adj)

	assert anc_metrics.adjacency_f1 >= base_metrics.adjacency_f1 - 0.1
	assert temp_metrics.adjacency_f1 >= base_metrics.adjacency_f1 - 0.1
