"""Integration tests pinning the adjacency convention across module boundaries.

These tests exist because a convention mismatch between the data generator
(``adjacency[child, parent]``) and the prior generator / soft-prior algorithms
(``adjacency[parent, child]``) went undetected by the rest of the suite: every
module was internally self-consistent, so only a test that crosses the
generator -> prior -> algorithm boundary with a *known* causal direction can
detect it.
"""

import numpy as np

from src.generators.linear_gaussian import SyntheticDataset, _sample_weights_and_data
from src.generators.prior_knowledge import generate_prior_knowledge
from src.models.soft_prior_ges import run_soft_prior_ges
from src.utils.metrics import compute_structural_metrics


def _two_node_dataset(seed: int = 0):
	"""X0 -> X1, stored by the generator as adjacency[1, 0] = 1."""
	adj = np.zeros((2, 2), dtype=int)
	adj[1, 0] = 1
	df, names = _sample_weights_and_data(
		adj, 4000, 1.5, 1.5, 1.0, np.random.default_rng(seed)
	)
	return SyntheticDataset(data=df, adjacency=adj, node_names=names), adj


def test_generator_row_is_child():
	"""The child accumulates parent signal plus noise, so it has larger variance."""
	ds, _ = _two_node_dataset()
	X = ds.data.to_numpy()
	assert X[:, 1].var() > X[:, 0].var(), (
		"adjacency[1, 0] = 1 must mean 0 -> 1 (row indexes the child)"
	)


def test_prior_statements_match_generator_direction():
	"""A present statement must name the true causal direction, not its reverse."""
	_, adj = _two_node_dataset()
	priors = generate_prior_knowledge(
		adj, coverage=1.0, error_rate=0.0, prior_mode="orientation", seed=0
	)
	present = [(s.i, s.j) for s in priors.statements if s.edge_present]
	assert present == [(0, 1)], f"expected the prior to assert 0 -> 1, got {present}"


def test_soft_prior_ges_recovers_true_direction():
	"""End-to-end: the estimate must match the truth, not its transpose."""
	ds, adj = _two_node_dataset()
	priors = generate_prior_knowledge(
		adj, coverage=1.0, error_rate=0.0, prior_mode="orientation", seed=0
	)
	est = run_soft_prior_ges(ds, priors, prior_scale=50.0).estimated_adjacency
	assert np.array_equal(est, adj), (
		f"estimate {est.tolist()} should equal truth {adj.tolist()}, "
		"not its transpose"
	)
	m = compute_structural_metrics(adj, est)
	assert m.orientation_f1 == 1.0 and m.shd == 0
