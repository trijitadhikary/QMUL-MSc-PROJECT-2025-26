"""Tests for active learning of prior knowledge."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data
from src.generators.prior_knowledge import PriorKnowledgeSet, PriorStatement
from src.models.active_learning import (
	build_priors_from_statements,
	bootstrap_edge_uncertainty,
	select_next_edge,
	simulate_expert_label,
)


@pytest.fixture
def dataset():
	return generate_linear_gaussian_dag_data(n_samples=200, n_nodes=4, edge_prob=0.4, seed=7)


def test_bootstrap_edge_uncertainty_shape(dataset):
	uncertainties = bootstrap_edge_uncertainty(dataset, n_bootstraps=5, seed=0)
	d = dataset.adjacency.shape[0]
	assert len(uncertainties) == d * (d - 1)
	for i in range(d):
		for j in range(d):
			if i == j:
				continue
			assert (i, j) in uncertainties
			assert 0.0 <= uncertainties[(i, j)] <= 1.0


def test_bootstrap_edge_uncertainty_reproducible(dataset):
	u1 = bootstrap_edge_uncertainty(dataset, n_bootstraps=10, seed=42)
	u2 = bootstrap_edge_uncertainty(dataset, n_bootstraps=10, seed=42)
	for key in u1:
		assert u1[key] == u2[key], f"Not reproducible for {key}"


def test_select_next_edge_returns_highest_uncertainty():
	uncertainties = {
		(0, 1): 0.1,
		(1, 2): 0.9,
		(2, 3): 0.5,
	}
	edge = select_next_edge(uncertainties)
	assert edge == (1, 2)


def test_select_next_edge_excludes_labeled():
	uncertainties = {
		(0, 1): 0.1,
		(1, 2): 0.9,
		(2, 3): 0.5,
	}
	edge = select_next_edge(uncertainties, labeled_edges={(1, 2)})
	assert edge == (2, 3)


def test_select_next_edge_no_unlabeled_raises():
	with pytest.raises(ValueError, match="No unlabeled"):
		select_next_edge({(0, 1): 0.5}, labeled_edges={(0, 1)})


def test_simulate_expert_label_present():
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	stmt = simulate_expert_label(adj, (0, 1), confidence=0.9)
	assert stmt.edge_present is True
	assert stmt.confidence == 0.9
	assert stmt.i == 0
	assert stmt.j == 1


def test_simulate_expert_label_absent():
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	stmt = simulate_expert_label(adj, (2, 3))
	assert stmt.edge_present is False


def test_build_priors_from_statements():
	stmts = [
		PriorStatement(i=0, j=1, edge_present=True, confidence=1.0),
		PriorStatement(i=1, j=2, edge_present=False, confidence=0.8),
	]
	priors = build_priors_from_statements(stmts, n_nodes=4)
	assert isinstance(priors, PriorKnowledgeSet)
	assert len(priors.statements) == 2
	assert priors.n_nodes == 4
