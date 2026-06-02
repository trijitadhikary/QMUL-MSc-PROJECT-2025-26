"""Tests for the experiment runner."""

import pandas as pd
import pytest

from src.experiments.runner import (
	ExperimentConfig,
	RunResult,
	build_noise_sweep,
	build_prior_quality_sweep,
	build_threshold_sweep,
	run_single,
	run_sweep,
)


# ---------------------------------------------------------------------------
# ExperimentConfig
# ---------------------------------------------------------------------------

def test_experiment_config_defaults():
	cfg = ExperimentConfig()
	assert cfg.n_samples == 500
	assert cfg.algorithm == "PC"
	assert cfg.snr is None


# ---------------------------------------------------------------------------
# run_single
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("algorithm", ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"])
def test_run_single_all_algorithms_succeed(algorithm):
	cfg = ExperimentConfig(
		n_samples=100,
		n_nodes=4,
		edge_prob=0.4,
		algorithm=algorithm,
		dag_seed=1,
		prior_seed=1,
	)
	result = run_single(cfg)
	assert result.success, f"{algorithm} failed: {result.error_message}"
	assert result.algorithm == algorithm


def test_run_single_with_noise():
	cfg = ExperimentConfig(
		n_samples=150,
		n_nodes=4,
		algorithm="GES",
		snr=2.0,
		dag_seed=2,
	)
	result = run_single(cfg)
	assert result.success


def test_run_single_metrics_in_range():
	cfg = ExperimentConfig(n_samples=150, n_nodes=4, algorithm="GES", dag_seed=3)
	result = run_single(cfg)
	assert result.shd >= 0
	assert 0.0 <= result.adjacency_f1 <= 1.0
	assert 0.0 <= result.orientation_f1 <= 1.0


def test_run_single_captures_error_gracefully():
	# n_nodes=1 is invalid — should fail gracefully rather than raise.
	cfg = ExperimentConfig(n_samples=100, n_nodes=1, algorithm="PC")
	result = run_single(cfg)
	assert not result.success
	assert result.error_message != ""


def test_run_single_unknown_algorithm_captured():
	cfg = ExperimentConfig.__new__(ExperimentConfig)
	object.__setattr__(cfg, "n_samples", 100)
	object.__setattr__(cfg, "n_nodes", 4)
	object.__setattr__(cfg, "edge_prob", 0.3)
	object.__setattr__(cfg, "mechanism", "linear")
	object.__setattr__(cfg, "snr", None)
	object.__setattr__(cfg, "algorithm", "UnknownAlgo")
	object.__setattr__(cfg, "prior_coverage", 1.0)
	object.__setattr__(cfg, "prior_error_rate", 0.0)
	object.__setattr__(cfg, "prior_confidence_scheme", "fixed")
	object.__setattr__(cfg, "prior_scale", 1.0)
	object.__setattr__(cfg, "dag_seed", 0)
	object.__setattr__(cfg, "prior_seed", 0)
	result = run_single(cfg)
	assert not result.success


# ---------------------------------------------------------------------------
# run_sweep
# ---------------------------------------------------------------------------

def test_run_sweep_returns_dataframe():
	configs = [
		ExperimentConfig(n_samples=100, n_nodes=4, algorithm="GES", dag_seed=1),
		ExperimentConfig(n_samples=100, n_nodes=4, algorithm="PC", dag_seed=1),
	]
	df = run_sweep(configs, verbose=False)
	assert isinstance(df, pd.DataFrame)
	assert len(df) == 2


def test_run_sweep_columns_present():
	cfg = ExperimentConfig(n_samples=100, n_nodes=4, algorithm="GES", dag_seed=1)
	df = run_sweep([cfg], verbose=False)
	for col in ["shd", "adjacency_f1", "orientation_f1", "algorithm", "success"]:
		assert col in df.columns


def test_run_sweep_optional_csv_saving(tmp_path):
	cfg = ExperimentConfig(n_samples=80, n_nodes=4, algorithm="GES", dag_seed=5)
	df = run_sweep(
		[cfg],
		verbose=False,
		save_generated_data=True,
		output_dir=tmp_path,
	)
	assert len(df) == 1
	data_files = list(tmp_path.glob("*_data.csv"))
	adj_files = list(tmp_path.glob("*_adjacency.csv"))
	assert len(data_files) == 1
	assert len(adj_files) == 1


# ---------------------------------------------------------------------------
# Sweep builders
# ---------------------------------------------------------------------------

def test_build_noise_sweep_count():
	configs = build_noise_sweep(
		snr_values=[None, 2.0, 1.0],
		algorithms=["PC", "GES"],
		seeds=[7, 42],
	)
	# 3 snr × 2 algorithms × 2 seeds = 12
	assert len(configs) == 12


def test_build_prior_quality_sweep_count():
	configs = build_prior_quality_sweep(
		error_rates=[0.0, 0.2, 0.4],
		algorithms=["SoftPriorGES"],
		seeds=[1],
	)
	# 3 error_rates × 1 algorithm × 1 seed = 3
	assert len(configs) == 3


def test_build_noise_sweep_snr_values_set_correctly():
	configs = build_noise_sweep(snr_values=[None, 3.0], algorithms=["GES"])
	snrs = {c.snr for c in configs}
	assert None in snrs
	assert 3.0 in snrs


# ---------------------------------------------------------------------------
# build_threshold_sweep
# ---------------------------------------------------------------------------

def test_build_threshold_sweep_count():
	configs = build_threshold_sweep(
		threshold_values=[0.0, 0.1, 0.3],
		algorithms=["NOTEARS", "SoftPriorNOTEARS"],
		seeds=[1, 2],
	)
	# 3 thresholds × 2 algos × 2 seeds = 12
	assert len(configs) == 12


def test_build_threshold_sweep_thresholds_set():
	configs = build_threshold_sweep(
		threshold_values=[0.0, 0.5],
		algorithms=["NOTEARS"],
		seeds=[1],
	)
	thresholds = {c.notears_w_threshold for c in configs}
	assert thresholds == {0.0, 0.5}


def test_build_threshold_sweep_only_notears_algorithms():
	configs = build_threshold_sweep(
		threshold_values=[0.3],
		algorithms=["NOTEARS", "PC"],
		seeds=[1],
	)
	# Should still be built — caller is responsible for sensible choices
	algos = {c.algorithm for c in configs}
	assert algos == {"NOTEARS", "PC"}
