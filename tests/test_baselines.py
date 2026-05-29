"""Tests for GES and NOTEARS baseline wrappers."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data, inject_noise
from src.models.ges import run_ges
from src.models.notears import run_notears
from src.models.result import AlgorithmResult, causallearn_graph_to_adjacency


@pytest.fixture
def small_dataset():
	return generate_linear_gaussian_dag_data(n_samples=200, n_nodes=4, edge_prob=0.4, seed=5)


# ---------------------------------------------------------------------------
# causallearn_graph_to_adjacency
# ---------------------------------------------------------------------------

def test_causallearn_converter_directed_edge():
	# causal-learn encoding: graph[i,j]=1, graph[j,i]=-1 → directed i→j
	g = np.zeros((3, 3), dtype=int)
	g[0, 1] = 1
	g[1, 0] = -1
	adj = causallearn_graph_to_adjacency(g)
	assert adj[0, 1] == 1
	assert adj[1, 0] == 0


def test_causallearn_converter_undirected_edge():
	# causal-learn encoding: graph[i,j]=1, graph[j,i]=1 → undirected
	g = np.zeros((3, 3), dtype=int)
	g[0, 1] = 1
	g[1, 0] = 1
	adj = causallearn_graph_to_adjacency(g)
	assert adj[0, 1] == 1
	assert adj[1, 0] == 1


def test_causallearn_converter_no_edge():
	g = np.zeros((3, 3), dtype=int)
	adj = causallearn_graph_to_adjacency(g)
	assert adj.sum() == 0


# ---------------------------------------------------------------------------
# GES
# ---------------------------------------------------------------------------

def test_ges_returns_algorithm_result(small_dataset):
	result = run_ges(small_dataset)
	assert isinstance(result, AlgorithmResult)
	assert result.algorithm == "GES"


def test_ges_output_shape(small_dataset):
	result = run_ges(small_dataset)
	n = small_dataset.adjacency.shape[0]
	assert result.estimated_adjacency.shape == (n, n)


def test_ges_binary_adjacency(small_dataset):
	result = run_ges(small_dataset)
	vals = set(result.estimated_adjacency.ravel().tolist())
	assert vals.issubset({0, 1})


def test_ges_no_self_loops(small_dataset):
	result = run_ges(small_dataset)
	assert np.trace(result.estimated_adjacency) == 0


def test_ges_preserves_true_adjacency(small_dataset):
	result = run_ges(small_dataset)
	np.testing.assert_array_equal(result.true_adjacency, small_dataset.adjacency)


def test_ges_on_noisy_data():
	dataset = generate_linear_gaussian_dag_data(n_samples=200, n_nodes=4, seed=3)
	noisy = inject_noise(dataset, snr=2.0, seed=0)
	result = run_ges(noisy)
	assert isinstance(result, AlgorithmResult)


# ---------------------------------------------------------------------------
# NOTEARS
# ---------------------------------------------------------------------------

def test_notears_returns_algorithm_result(small_dataset):
	result = run_notears(small_dataset)
	assert isinstance(result, AlgorithmResult)
	assert result.algorithm == "NOTEARS"


def test_notears_output_shape(small_dataset):
	result = run_notears(small_dataset)
	n = small_dataset.adjacency.shape[0]
	assert result.estimated_adjacency.shape == (n, n)


def test_notears_binary_adjacency(small_dataset):
	result = run_notears(small_dataset)
	vals = set(result.estimated_adjacency.ravel().tolist())
	assert vals.issubset({0, 1})


def test_notears_no_self_loops(small_dataset):
	result = run_notears(small_dataset)
	assert np.trace(result.estimated_adjacency) == 0


def test_notears_invalid_lambda_raises(small_dataset):
	with pytest.raises(ValueError, match="lambda1"):
		run_notears(small_dataset, lambda1=-0.1)


def test_notears_invalid_threshold_raises(small_dataset):
	with pytest.raises(ValueError, match="w_threshold"):
		run_notears(small_dataset, w_threshold=-1.0)
