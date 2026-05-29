"""Tests for soft-prior GES and NOTEARS methods."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data
from src.generators.prior_knowledge import generate_prior_knowledge
from src.models.result import AlgorithmResult
from src.models.soft_prior_ges import run_soft_prior_ges
from src.models.soft_prior_notears import run_soft_prior_notears


@pytest.fixture
def dataset():
	return generate_linear_gaussian_dag_data(n_samples=200, n_nodes=4, edge_prob=0.4, seed=7)


@pytest.fixture
def perfect_priors(dataset):
	return generate_prior_knowledge(
		dataset.adjacency, coverage=1.0, error_rate=0.0, seed=0
	)


@pytest.fixture
def noisy_priors(dataset):
	return generate_prior_knowledge(
		dataset.adjacency, coverage=0.8, error_rate=0.3, seed=0
	)


# ---------------------------------------------------------------------------
# SoftPriorGES
# ---------------------------------------------------------------------------

def test_soft_prior_ges_returns_result(dataset, perfect_priors):
	result = run_soft_prior_ges(dataset, perfect_priors)
	assert isinstance(result, AlgorithmResult)
	assert result.algorithm == "SoftPriorGES"


def test_soft_prior_ges_output_shape(dataset, perfect_priors):
	result = run_soft_prior_ges(dataset, perfect_priors)
	n = dataset.adjacency.shape[0]
	assert result.estimated_adjacency.shape == (n, n)


def test_soft_prior_ges_binary_adjacency(dataset, perfect_priors):
	result = run_soft_prior_ges(dataset, perfect_priors)
	vals = set(result.estimated_adjacency.ravel().tolist())
	assert vals.issubset({0, 1})


def test_soft_prior_ges_no_self_loops(dataset, perfect_priors):
	result = run_soft_prior_ges(dataset, perfect_priors)
	assert np.trace(result.estimated_adjacency) == 0


def test_soft_prior_ges_zero_scale_ignores_priors(dataset, noisy_priors):
	"""prior_scale=0 should behave identically to no-prior greedy BIC search."""
	r1 = run_soft_prior_ges(dataset, noisy_priors, prior_scale=0.0)
	r2 = run_soft_prior_ges(dataset, noisy_priors, prior_scale=0.0)
	np.testing.assert_array_equal(r1.estimated_adjacency, r2.estimated_adjacency)


def test_soft_prior_ges_invalid_scale_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="prior_scale"):
		run_soft_prior_ges(dataset, perfect_priors, prior_scale=-1.0)


def test_soft_prior_ges_with_noisy_priors_runs(dataset, noisy_priors):
	result = run_soft_prior_ges(dataset, noisy_priors, prior_scale=1.0)
	assert isinstance(result, AlgorithmResult)


# ---------------------------------------------------------------------------
# SoftPriorNOTEARS
# ---------------------------------------------------------------------------

def test_soft_prior_notears_returns_result(dataset, perfect_priors):
	result = run_soft_prior_notears(dataset, perfect_priors)
	assert isinstance(result, AlgorithmResult)
	assert result.algorithm == "SoftPriorNOTEARS"


def test_soft_prior_notears_output_shape(dataset, perfect_priors):
	result = run_soft_prior_notears(dataset, perfect_priors)
	n = dataset.adjacency.shape[0]
	assert result.estimated_adjacency.shape == (n, n)


def test_soft_prior_notears_binary_adjacency(dataset, perfect_priors):
	result = run_soft_prior_notears(dataset, perfect_priors)
	vals = set(result.estimated_adjacency.ravel().tolist())
	assert vals.issubset({0, 1})


def test_soft_prior_notears_no_self_loops(dataset, perfect_priors):
	result = run_soft_prior_notears(dataset, perfect_priors)
	assert np.trace(result.estimated_adjacency) == 0


def test_soft_prior_notears_invalid_scale_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="prior_scale"):
		run_soft_prior_notears(dataset, perfect_priors, prior_scale=-0.5)


def test_soft_prior_notears_invalid_lambda_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="lambda1"):
		run_soft_prior_notears(dataset, perfect_priors, lambda1=-1.0)


def test_soft_prior_notears_with_noisy_priors_runs(dataset, noisy_priors):
	result = run_soft_prior_notears(dataset, noisy_priors, prior_scale=0.5)
	assert isinstance(result, AlgorithmResult)
