"""Tests for noise injection utilities."""

import numpy as np
import pytest

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data, inject_noise


@pytest.fixture
def clean_dataset():
	return generate_linear_gaussian_dag_data(n_samples=200, n_nodes=4, edge_prob=0.5, seed=1)


def test_inject_noise_snr_returns_same_shape(clean_dataset):
	noisy = inject_noise(clean_dataset, snr=2.0, seed=0)
	assert noisy.data.shape == clean_dataset.data.shape
	assert noisy.adjacency.shape == clean_dataset.adjacency.shape
	assert noisy.node_names == clean_dataset.node_names


def test_inject_noise_snr_changes_data(clean_dataset):
	noisy = inject_noise(clean_dataset, snr=1.0, seed=0)
	assert not np.allclose(noisy.data.values, clean_dataset.data.values)


def test_inject_noise_preserves_adjacency(clean_dataset):
	noisy = inject_noise(clean_dataset, snr=2.0, seed=0)
	np.testing.assert_array_equal(noisy.adjacency, clean_dataset.adjacency)


def test_inject_noise_measurement_scale(clean_dataset):
	noisy = inject_noise(clean_dataset, measurement_noise_scale=0.5, noise_type="measurement", seed=0)
	assert noisy.data.shape == clean_dataset.data.shape


def test_inject_noise_reproducible(clean_dataset):
	n1 = inject_noise(clean_dataset, snr=2.0, seed=99)
	n2 = inject_noise(clean_dataset, snr=2.0, seed=99)
	np.testing.assert_array_equal(n1.data.values, n2.data.values)


def test_inject_noise_different_seeds_differ(clean_dataset):
	n1 = inject_noise(clean_dataset, snr=2.0, seed=1)
	n2 = inject_noise(clean_dataset, snr=2.0, seed=2)
	assert not np.allclose(n1.data.values, n2.data.values)


def test_inject_noise_raises_on_both_params(clean_dataset):
	with pytest.raises(ValueError, match="exactly one"):
		inject_noise(clean_dataset, snr=2.0, measurement_noise_scale=0.5)


def test_inject_noise_raises_on_neither_param(clean_dataset):
	with pytest.raises(ValueError, match="exactly one"):
		inject_noise(clean_dataset)


def test_inject_noise_raises_on_invalid_snr(clean_dataset):
	with pytest.raises(ValueError, match="snr must be positive"):
		inject_noise(clean_dataset, snr=-1.0)


def test_inject_noise_raises_on_invalid_noise_type(clean_dataset):
	with pytest.raises(ValueError, match="noise_type"):
		inject_noise(clean_dataset, measurement_noise_scale=0.5, noise_type="invalid")  # type: ignore
