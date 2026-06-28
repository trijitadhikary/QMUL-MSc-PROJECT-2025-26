"""Experiment sweep comparing per-edge scale schemes against baseline.

Compares the following schemes across noise levels and prior error rates:
- Baseline (no per-edge scaling, global prior_scale adaptive)
- Random per-edge weights (α_ij ~ Uniform(0.1, 2.0))
- Uniform per-edge weights (α_ij = 1.0)
- Correctness-proportional (α_ij = 2.0 correct / 0.5 incorrect)

Usage:
    python run_per_edge_sweep.py
"""

import pandas as pd

from src.experiments.runner import (
    ExperimentConfig,
    run_sweep,
)

_SEEDS = list(range(5))
_N_SAMPLES = 300
_N_NODES = 5
_EDGE_PROB = 0.4
_MECHANISMS = ["linear", "tanh", "quadratic", "cubic"]
_SNR_VALUES = [None, 2.0, 1.0]
_ERROR_RATES = [0.0, 0.1, 0.3]
_OUTPUT = "data/per_edge_scale_sweep.csv"


def _configs_noise_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for snr in _SNR_VALUES:
                # Baseline (global prior_scale, adaptive)
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB, mechanism=mechanism,
                    snr=snr, algorithm="SoftPriorGES",
                    prior_coverage=0.8, prior_error_rate=0.1,
                    prior_scale=1.0, prior_scale_adaptive=True,
                    prior_confidence_scheme="fixed",
                    prior_per_edge_scale_scheme=None,
                    use_confidence_as_scale=False,
                    dag_seed=seed, prior_seed=seed,
                ))
                # Uniform per-edge
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB, mechanism=mechanism,
                    snr=snr, algorithm="SoftPriorGES",
                    prior_coverage=0.8, prior_error_rate=0.1,
                    prior_scale=1.0, prior_scale_adaptive=False,
                    prior_confidence_scheme="fixed",
                    prior_per_edge_scale_scheme="uniform",
                    use_confidence_as_scale=True,
                    dag_seed=seed, prior_seed=seed,
                ))
                # Random per-edge
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB, mechanism=mechanism,
                    snr=snr, algorithm="SoftPriorGES",
                    prior_coverage=0.8, prior_error_rate=0.1,
                    prior_scale=1.0, prior_scale_adaptive=False,
                    prior_confidence_scheme="fixed",
                    prior_per_edge_scale_scheme="random",
                    use_confidence_as_scale=True,
                    dag_seed=seed, prior_seed=seed,
                ))
    return configs


def _configs_quality_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for err in _ERROR_RATES:
                # Baseline
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB, mechanism=mechanism,
                    snr=2.0, algorithm="SoftPriorGES",
                    prior_coverage=0.8, prior_error_rate=err,
                    prior_scale=1.0, prior_scale_adaptive=False,
                    prior_confidence_scheme="fixed",
                    prior_per_edge_scale_scheme=None,
                    use_confidence_as_scale=False,
                    dag_seed=seed, prior_seed=seed,
                ))
                # Correctness-proportional
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB, mechanism=mechanism,
                    snr=2.0, algorithm="SoftPriorGES",
                    prior_coverage=0.8, prior_error_rate=err,
                    prior_scale=1.0, prior_scale_adaptive=False,
                    prior_confidence_scheme="fixed",
                    prior_per_edge_scale_scheme="correctness_proportional",
                    use_confidence_as_scale=True,
                    dag_seed=seed, prior_seed=seed,
                ))
    return configs


if __name__ == "__main__":
    print("=== Per-Edge Scale Sweep: Noise Sensitivity ===\n")
    dfs_noise = [run_sweep(_configs_noise_sweep(), verbose=True)]

    print("\n=== Per-Edge Scale Sweep: Prior Quality ===\n")
    dfs_quality = [run_sweep(_configs_quality_sweep(), verbose=True)]

    combined = pd.concat(dfs_noise + dfs_quality, ignore_index=True)
    combined.to_csv(_OUTPUT, index=False)
    print(f"\nResults saved to {_OUTPUT}")
    print(f"Total runs: {len(combined)}")
