from src.models.pc_experiment import run_pc_on_synthetic_data


def test_run_pc_on_synthetic_data_matrix_shapes_match() -> None:
	result = run_pc_on_synthetic_data(n_samples=150, n_nodes=5, edge_prob=0.35, alpha=0.05, seed=123)

	assert result.data.shape == (150, 5)
	assert result.true_adjacency.shape == (5, 5)
	assert result.estimated_graph_matrix.shape == (5, 5)