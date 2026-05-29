import networkx as nx

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data


def test_generate_linear_gaussian_dag_data_shapes_and_dag() -> None:
	dataset = generate_linear_gaussian_dag_data(n_samples=120, n_nodes=6, edge_prob=0.4, seed=42)

	assert dataset.data.shape == (120, 6)
	assert dataset.adjacency.shape == (6, 6)
	assert dataset.node_names == ["X0", "X1", "X2", "X3", "X4", "X5"]

	graph = nx.DiGraph(dataset.adjacency)
	assert nx.is_directed_acyclic_graph(graph)