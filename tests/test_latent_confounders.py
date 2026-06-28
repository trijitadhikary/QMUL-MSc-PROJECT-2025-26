"""Tests for the latent confounder data generator."""

import numpy as np
import pytest

from src.generators.latent_confounders import generate_latent_confounder_data
from src.generators.linear_gaussian import SyntheticDataset


class TestGenerateLatentConfounderData:
    def test_basic_shape(self):
        dataset = generate_latent_confounder_data(
            n_samples=200, n_observed=5, n_latent=2, seed=42,
        )
        assert isinstance(dataset, SyntheticDataset)
        assert dataset.data.shape == (200, 5)
        assert dataset.adjacency.shape == (5, 5)
        assert len(dataset.node_names) == 5

    def test_adjacency_is_lower_triangular(self):
        dataset = generate_latent_confounder_data(
            n_samples=100, n_observed=5, n_latent=2, seed=42,
        )
        adj = dataset.adjacency
        assert np.allclose(adj, np.tril(adj))
        assert np.all(np.diag(adj) == 0)

    def test_no_observed_edges_when_obs_edge_prob_zero(self):
        dataset = generate_latent_confounder_data(
            n_samples=100, n_observed=5, n_latent=1,
            obs_edge_prob=0.0, latent_edge_prob=0.5, seed=42,
        )
        adj = dataset.adjacency
        assert adj.sum() == 0

    def test_multiple_latents(self):
        dataset = generate_latent_confounder_data(
            n_samples=100, n_observed=5, n_latent=3,
            obs_edge_prob=0.3, latent_edge_prob=0.5, seed=42,
        )
        assert dataset.data.shape[1] == 5
        assert dataset.adjacency.shape == (5, 5)

    def test_data_is_finite(self):
        dataset = generate_latent_confounder_data(
            n_samples=200, n_observed=5, n_latent=2, seed=42,
        )
        assert np.all(np.isfinite(dataset.data.to_numpy()))

    def test_deterministic_seed(self):
        d1 = generate_latent_confounder_data(n_samples=100, n_observed=5, n_latent=2, seed=0)
        d2 = generate_latent_confounder_data(n_samples=100, n_observed=5, n_latent=2, seed=0)
        assert np.allclose(d1.data.to_numpy(), d2.data.to_numpy())
        assert np.allclose(d1.adjacency, d2.adjacency)

    def test_invalid_args(self):
        with pytest.raises(ValueError, match="n_observed must be > 1"):
            generate_latent_confounder_data(n_observed=1, n_latent=1)
        with pytest.raises(ValueError, match="n_latent must be > 0"):
            generate_latent_confounder_data(n_observed=5, n_latent=0)
