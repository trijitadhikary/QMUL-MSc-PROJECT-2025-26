"""Experiment sweep: confidence penalty forms for SoftPriorGES.

Compares ``"linear"`` (baseline), ``"squared"``, and ``"neg_log"`` forms
across noise levels and prior error rates.

Usage:
    python run_confidence_form_sweep.py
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
_FORMS = ["linear", "squared", "neg_log"]
_OUTPUT = "data/confidence_form_sweep.csv"


def _configs_noise_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for snr in _SNR_VALUES:
                for form in _FORMS:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                        edge_prob=_EDGE_PROB, mechanism=mechanism,
                        snr=snr, algorithm="SoftPriorGES",
                        prior_coverage=0.8, prior_error_rate=0.1,
                        prior_scale=1.0, prior_scale_adaptive=True,
                        prior_confidence_scheme="fixed",
                        prior_per_edge_scale_scheme=None,
                        use_confidence_as_scale=False,
                        confidence_penalty_form=form,
                        dag_seed=seed, prior_seed=seed,
                    ))
    return configs


def _configs_quality_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for mechanism in _MECHANISMS:
        for seed in _SEEDS:
            for err in _ERROR_RATES:
                for form in _FORMS:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES,
                        edge_prob=_EDGE_PROB, mechanism=mechanism,
                        snr=2.0, algorithm="SoftPriorGES",
                        prior_coverage=0.8, prior_error_rate=err,
                        prior_scale=1.0, prior_scale_adaptive=True,
                        prior_confidence_scheme="fixed",
                        prior_per_edge_scale_scheme=None,
                        use_confidence_as_scale=False,
                        confidence_penalty_form=form,
                        dag_seed=seed, prior_seed=seed,
                    ))
    return configs


if __name__ == "__main__":
    print("=== Confidence Form Sweep: Noise Sensitivity ===\n")
    dfs_noise = [run_sweep(_configs_noise_sweep(), verbose=True)]

    print("\n=== Confidence Form Sweep: Prior Quality ===\n")
    dfs_quality = [run_sweep(_configs_quality_sweep(), verbose=True)]

    combined = pd.concat(dfs_noise + dfs_quality, ignore_index=True)
    combined.to_csv(_OUTPUT, index=False)
    print(f"\nResults saved to {_OUTPUT}")
    print(f"Total runs: {len(combined)}")
