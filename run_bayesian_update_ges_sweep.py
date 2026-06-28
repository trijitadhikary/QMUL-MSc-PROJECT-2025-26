"""Experiment sweep: Bayesian confidence updating for SoftPriorGES.

Tests SoftPriorGES with various ``bayesian_update_eta`` values across
noise levels and prior error rates.

Usage:
    python run_bayesian_update_ges_sweep.py
"""

import pandas as pd

from src.experiments.runner import (
    ExperimentConfig,
    run_sweep,
)

_SEEDS = list(range(3))
_N_SAMPLES = 300
_N_NODES = 5
_EDGE_PROB = 0.4
_MECHANISMS = ["linear", "tanh", "quadratic", "cubic"]
_SNR_VALUES = [None, 2.0, 1.0]
_ERROR_RATES = [0.0, 0.1, 0.3]
_ETA_VALUES = [0.0, 0.2, 0.5]
_OUTPUT = "data/bayesian_update_ges_sweep.csv"


def _configs_noise_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for snr in _SNR_VALUES:
                for eta in _ETA_VALUES:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                        edge_prob=_EDGE_PROB, mechanism=mechanism,
                        snr=snr, algorithm="SoftPriorGES",
                        prior_coverage=0.8, prior_error_rate=0.1,
                        prior_scale=1.0, prior_scale_adaptive=True,
                        prior_confidence_scheme="fixed",
                        prior_per_edge_scale_scheme=None,
                        use_confidence_as_scale=False,
                        bayesian_update_eta=eta,
                        bayesian_update_rounds=2,
                        dag_seed=seed, prior_seed=seed,
                    ))
    return configs


def _configs_quality_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for err in _ERROR_RATES:
                for eta in _ETA_VALUES:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                        edge_prob=_EDGE_PROB, mechanism=mechanism,
                        snr=2.0, algorithm="SoftPriorGES",
                        prior_coverage=0.8, prior_error_rate=err,
                        prior_scale=1.0, prior_scale_adaptive=False,
                        prior_confidence_scheme="fixed",
                        prior_per_edge_scale_scheme=None,
                        use_confidence_as_scale=False,
                        bayesian_update_eta=eta,
                        bayesian_update_rounds=2,
                        dag_seed=seed, prior_seed=seed,
                    ))
    return configs


if __name__ == "__main__":
    print("=== GES Bayesian Update Sweep: Noise Sensitivity ===\n")
    dfs_noise = [run_sweep(_configs_noise_sweep(), verbose=True)]

    print("\n=== GES Bayesian Update Sweep: Prior Quality ===\n")
    dfs_quality = [run_sweep(_configs_quality_sweep(), verbose=True)]

    combined = pd.concat(dfs_noise + dfs_quality, ignore_index=True)
    combined.to_csv(_OUTPUT, index=False)
    print(f"\nResults saved to {_OUTPUT}")
    print(f"Total runs: {len(combined)}")
