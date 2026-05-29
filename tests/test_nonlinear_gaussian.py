"""Tests for the nonlinear DAG data generator."""

import networkx as nx
import numpy as np
import pytest

from src.generators.nonlinear_gaussian import generate_nonlinear_dag_data


@pytest.mark.parametrize("mechanism", ["tanh", "quadratic", "cubic"])
def test_nonlinear_generator_shapes(mechanism):
	dataset = generate_nonlinear_dag_data(
		n_samples=150, n_nodes=5, edge_prob=0.4, mechanism=mechanism, seed=7
	)
	assert dataset.data.shape == (150, 5)
	assert dataset.adjacency.shape == (5, 5)
	assert dataset.node_names == [f"X{i}" for i in range(5)]


@pytest.mark.parametrize("mechanism", ["tanh", "quadratic", "cubic"])
def test_nonlinear_generator_produces_dag(mechanism):
	dataset = generate_nonlinear_dag_data(n_nodes=6, mechanism=mechanism, seed=10)
	g = nx.DiGraph(dataset.adjacency)
	assert nx.is_directed_acyclic_graph(g)


@pytest.mark.parametrize("mechanism", ["tanh", "quadratic", "cubic"])
def test_nonlinear_generator_reproducible(mechanism):
	d1 = generate_nonlinear_dag_data(n_samples=100, mechanism=mechanism, seed=3)
	d2 = generate_nonlinear_dag_data(n_samples=100, mechanism=mechanism, seed=3)
	np.testing.assert_array_equal(d1.data.values, d2.data.values)


def test_nonlinear_generator_no_nans():
	dataset = generate_nonlinear_dag_data(n_samples=200, n_nodes=5, mechanism="cubic", seed=1)
	assert not dataset.data.isnull().any().any()


def test_nonlinear_generator_invalid_mechanism():
	with pytest.raises(ValueError, match="mechanism"):
		generate_nonlinear_dag_data(mechanism="sigmoid")  # type: ignore


def test_nonlinear_generator_invalid_n_nodes():
	with pytest.raises(ValueError, match="n_nodes"):
		generate_nonlinear_dag_data(n_nodes=1)


def test_nonlinear_generator_invalid_n_samples():
	with pytest.raises(ValueError, match="n_samples"):
		generate_nonlinear_dag_data(n_samples=0)
