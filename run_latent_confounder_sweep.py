"""Experiment sweep: impact of latent confounders on causal discovery.

Compares PC, GES, NOTEARS, and SoftPriorGES with and without latent
(hidden) confounders across different numbers of latents and latent-edge
densities.

Usage:
    python run_latent_confounder_sweep.py
"""

import pandas as pd

from src.experiments.runner import (
    ExperimentConfig,
    run_sweep,
)

_N_SAMPLES = 500
_N_NODES = 5
_EDGE_PROB = 0.4
_SEEDS = list(range(3))

ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES"]
N_LATENT_VALUES = [0, 1, 2, 4]
LATENT_EDGE_PROBS = [0.2, 0.4, 0.6]

SOFT_PRIOR_CONFIG = dict(
    prior_mode="adjacency",
    prior_type="edge",
    prior_coverage=0.8,
    prior_error_rate=0.1,
    prior_scale=1.0,
    prior_scale_adaptive=True,
    prior_confidence_scheme="fixed",
    prior_per_edge_scale_scheme=None,
    use_confidence_as_scale=False,
)


def _configs() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for seed in _SEEDS:
        for algo in ALGORITHMS:
            for n_latent in N_LATENT_VALUES:
                if n_latent == 0:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES,
                        n_nodes=_N_NODES,
                        edge_prob=_EDGE_PROB,
                        mechanism="linear",
                        snr=None,
                        algorithm=algo,
                        n_latent=0,
                        dag_seed=seed,
                        prior_seed=seed,
                        **SOFT_PRIOR_CONFIG,
                    ))
                else:
                    for l_edge_prob in LATENT_EDGE_PROBS:
                        configs.append(ExperimentConfig(
                            n_samples=_N_SAMPLES,
                            n_nodes=_N_NODES,
                            edge_prob=_EDGE_PROB,
                            mechanism="linear",
                            snr=None,
                            algorithm=algo,
                            n_latent=n_latent,
                            latent_edge_prob=l_edge_prob,
                            dag_seed=seed,
                            prior_seed=seed,
                            **SOFT_PRIOR_CONFIG,
                        ))
    return configs


if __name__ == "__main__":
    configs = _configs()
    print(f"=== Latent Confounder Sweep: {len(configs)} runs ===\n")
    result = run_sweep(configs, verbose=True)
    result.to_csv("data/latent_confounder_sweep.csv", index=False)
    print(f"\nResults saved to data/latent_confounder_sweep.csv")
    print(f"Total runs: {len(result)}")
