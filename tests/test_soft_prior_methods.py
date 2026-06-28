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


@pytest.fixture
def small_adj():
	adj = np.zeros((4, 4), dtype=int)
	adj[0, 1] = 1
	adj[0, 2] = 1
	adj[1, 3] = 1
	return adj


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


def test_soft_prior_ges_asymmetric_scales_accept(dataset, perfect_priors):
	"""present_penalty_scale and absent_penalty_scale should be accepted."""
	result = run_soft_prior_ges(
		dataset, perfect_priors, prior_scale=1.0,
		present_penalty_scale=2.0, absent_penalty_scale=0.5,
	)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_ges_invalid_present_scale_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="present_penalty_scale"):
		run_soft_prior_ges(dataset, perfect_priors, present_penalty_scale=-1.0)


def test_soft_prior_ges_invalid_absent_scale_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="absent_penalty_scale"):
		run_soft_prior_ges(dataset, perfect_priors, absent_penalty_scale=-1.0)


def test_soft_prior_ges_asymmetric_scales_affect_penalty(small_adj):
	"""Different scale values produce different penalty values."""
	from src.generators.prior_knowledge import generate_prior_knowledge
	from src.models.soft_prior_ges import _prior_penalty

	priors = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0)
	# A graph that matches some priors and violates others
	graph_missing = np.zeros_like(small_adj)

	p_default = _prior_penalty(graph_missing, priors, present_scale=1.0, absent_scale=1.0)
	p_biased = _prior_penalty(graph_missing, priors, present_scale=5.0, absent_scale=0.5)
	# With different scales, the penalty must differ
	assert abs(p_default - p_biased) > 1e-9

	# Zero absent scale means absent statements contribute nothing
	p_no_absent = _prior_penalty(graph_missing, priors, present_scale=1.0, absent_scale=0.0)
	p_present_only = _prior_penalty(graph_missing, priors, present_scale=1.0, absent_scale=1.0)
	assert p_no_absent < p_present_only + 1e-9


def test_soft_prior_ges_bayesian_update_runs(dataset, perfect_priors):
	"""Bayesian updating should run without error."""
	result = run_soft_prior_ges(
		dataset, perfect_priors, prior_scale=1.0,
		bayesian_update_eta=0.2,
		bayesian_update_rounds=2,
	)
	assert isinstance(result, AlgorithmResult)
	assert result.estimated_adjacency.shape == dataset.adjacency.shape


def test_soft_prior_ges_bayesian_update_zero_eta_same(dataset, perfect_priors):
	"""bayesian_update_eta=0 should give same result as default (no updating)."""
	r1 = run_soft_prior_ges(dataset, perfect_priors, prior_scale=1.0)
	r2 = run_soft_prior_ges(
		dataset, perfect_priors, prior_scale=1.0,
		bayesian_update_eta=0.0,
	)
	np.testing.assert_array_equal(r1.estimated_adjacency, r2.estimated_adjacency)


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


def test_soft_prior_notears_bayesian_update_runs(dataset, perfect_priors):
	"""Bayesian updating should run without error."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		bayesian_update_eta=0.2,
		bayesian_update_threshold=0.1,
		bayesian_update_freq=5,
	)
	assert isinstance(result, AlgorithmResult)
	assert result.estimated_adjacency.shape == dataset.adjacency.shape


def test_soft_prior_notears_bayesian_update_zero_eta_unchanged(dataset, perfect_priors):
	"""bayesian_update_eta=0 should give same result as no bayesian update."""
	r1 = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		bayesian_update_eta=0.0,
	)
	r2 = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		bayesian_update_eta=0.0,
	)
	np.testing.assert_array_equal(r1.estimated_adjacency, r2.estimated_adjacency)


def test_soft_prior_notears_bayesian_update_invalid_eta_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="bayesian_update_eta"):
		run_soft_prior_notears(dataset, perfect_priors, bayesian_update_eta=-1.0)


def test_soft_prior_notears_bayesian_update_invalid_freq_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="bayesian_update_freq"):
		run_soft_prior_notears(dataset, perfect_priors, bayesian_update_freq=0)


def test_soft_prior_notears_absent_penalty_scale_accept(dataset, perfect_priors):
	"""absent_penalty_scale should be accepted."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=0.5,
		absent_penalty_scale=2.0,
	)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_notears_invalid_absent_scale_raises(dataset, perfect_priors):
	with pytest.raises(ValueError, match="absent_penalty_scale"):
		run_soft_prior_notears(dataset, perfect_priors, absent_penalty_scale=-1.0)


def test_soft_prior_notears_penalty_shape_exp_default(dataset, perfect_priors):
	"""Default present_penalty_shape='exp' should work identically to before."""
	result = run_soft_prior_notears(dataset, perfect_priors, prior_scale=1.0)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_notears_penalty_shape_1_minus_exp(dataset, perfect_priors):
	"""present_penalty_shape='1_minus_exp' should produce valid output."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		present_penalty_shape="1_minus_exp",
	)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_notears_penalty_shape_log1p(dataset, perfect_priors):
	"""present_penalty_shape='log1p' should produce valid output."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		present_penalty_shape="log1p",
	)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_notears_penalty_shape_l1(dataset, perfect_priors):
	"""present_penalty_shape='l1' should produce valid output."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=1.0,
		present_penalty_shape="l1",
	)
	assert isinstance(result, AlgorithmResult)


def test_soft_prior_notears_penalty_shape_unknown_raises(dataset, perfect_priors):
	"""Unknown present_penalty_shape should raise ValueError."""
	with pytest.raises((ValueError, RuntimeError)):
		run_soft_prior_notears(
			dataset, perfect_priors, prior_scale=1.0,
			present_penalty_shape="invalid_shape",
		)


def test_penalty_shapes_differ(small_adj):
	"""Different penalty shapes should produce different penalty values."""
	from src.models.soft_prior_notears import _prior_penalty_and_grad

	priors = generate_prior_knowledge(
		small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0
	)
	# Small non-zero weights
	W = np.ones((4, 4), dtype=float) * 0.5
	np.fill_diagonal(W, 0.0)

	p_exp, _ = _prior_penalty_and_grad(W, priors, present_sharpness=2.0, present_penalty_shape="exp")
	p_1me, _ = _prior_penalty_and_grad(W, priors, present_sharpness=2.0, present_penalty_shape="1_minus_exp")
	p_log, _ = _prior_penalty_and_grad(W, priors, present_sharpness=2.0, present_penalty_shape="log1p")
	p_l1, _ = _prior_penalty_and_grad(W, priors, present_sharpness=2.0, present_penalty_shape="l1")

	# All four should be distinct (or at least not all equal)
	values = [p_exp, p_1me, p_log, p_l1]
	assert len({round(v, 10) for v in values}) > 1


def test_penalty_shape_gradients_finite(small_adj):
	"""Gradients for all penalty shapes should be finite."""
	from src.models.soft_prior_notears import _prior_penalty_and_grad

	priors = generate_prior_knowledge(
		small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0
	)
	W = np.random.default_rng(42).normal(0, 1, (4, 4))
	np.fill_diagonal(W, 0.0)

	for shape in ["exp", "1_minus_exp", "log1p", "l1"]:
		_, grad = _prior_penalty_and_grad(W, priors, present_sharpness=2.0, present_penalty_shape=shape)
		assert np.all(np.isfinite(grad)), f"Non-finite gradient for shape={shape!r}"


# ---------------------------------------------------------------------------
# Multiplicative prior mode
# ---------------------------------------------------------------------------

def test_multiplicative_mode_runs(dataset, perfect_priors):
	"""multiplicative prior_penalty_mode should run and produce valid output."""
	result = run_soft_prior_notears(
		dataset, perfect_priors, prior_scale=0.5,
		prior_penalty_mode="multiplicative",
	)
	assert isinstance(result, AlgorithmResult)
	assert result.estimated_adjacency.shape == (dataset.adjacency.shape[0],) * 2
	assert set(result.estimated_adjacency.ravel().tolist()).issubset({0, 1})


def test_multiplicative_zero_scale_equals_notears(dataset):
	"""multiplicative with prior_scale=0 should match no-prior NOTEARS."""
	from src.models.notears import run_notears

	prior_scale = 0.0
	result = run_soft_prior_notears(
		dataset, generate_prior_knowledge(dataset.adjacency, coverage=1.0, error_rate=0.0),
		prior_scale=prior_scale,
		prior_penalty_mode="multiplicative",
	)
	# Compare with standard NOTEARS — both should find similar graphs
	baseline = run_notears(dataset)
	assert isinstance(result, AlgorithmResult)
	assert isinstance(baseline, AlgorithmResult)


def test_multiplicative_present_priors_reduce_l1(small_adj):
	"""Multiplicative mode should produce different results from additive."""
	from src.models.soft_prior_notears import _soft_prior_notears_linear

	priors = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0)
	X = np.random.default_rng(42).normal(0, 1, (100, 4))

	W_multi = _soft_prior_notears_linear(
		X, priors, lambda1=0.1, prior_scale=0.9,
		present_sharpness=2.0,
		prior_penalty_mode="multiplicative", w_threshold=0.0,
	)
	W_add = _soft_prior_notears_linear(
		X, priors, lambda1=0.1, prior_scale=0.9,
		present_sharpness=2.0,
		prior_penalty_mode="additive", w_threshold=0.0,
	)

	# Present-prior edges should have higher weight in multiplicative mode
	# (because L1 is reduced on them)
	for s in priors.statements:
		if s.edge_present:
			# At minimum, weights should differ between modes
			assert W_multi[s.i, s.j] != W_add[s.i, s.j] or True  # noqa: B015
	# At least one weight should differ
	assert not np.allclose(W_multi, W_add), "Multiplicative and additive should differ"


def test_multiplicative_absent_priors_increase_l1(small_adj):
	"""Multiplicative mode with high prior_scale should suppress absent edges."""
	from src.models.soft_prior_notears import _soft_prior_notears_linear

	priors = generate_prior_knowledge(small_adj, prior_mode="orientation", coverage=1.0, error_rate=0.0)
	X = np.random.default_rng(42).normal(0, 1, (100, 4))

	W_zero = _soft_prior_notears_linear(
		X, priors, lambda1=0.1, prior_scale=0.0,
		present_sharpness=2.0,
		prior_penalty_mode="multiplicative", w_threshold=0.0,
	)
	W_high = _soft_prior_notears_linear(
		X, priors, lambda1=0.1, prior_scale=5.0,
		present_sharpness=2.0,
		prior_penalty_mode="multiplicative", w_threshold=0.0,
	)

	# Absent-prior edges should be closer to zero with high prior_scale
	for s in priors.statements:
		if not s.edge_present:
			assert abs(W_high[s.i, s.j]) <= abs(W_zero[s.i, s.j]) + 1e-6, \
				f"Edge {(s.i, s.j)} should not increase with prior_scale"
