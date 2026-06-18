"""Scale sweep: prior-guided search order on 10-node and 20-node graphs.

Tests SoftPriorGES with and without prior_search_order at multiple graph
sizes to see if the search-order guidance helps more on larger graphs.
"""
from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import pandas as pd

from src.experiments.runner import ExperimentConfig, run_sweep


_MECHANISMS = ["linear", "tanh"]
_SEEDS = list(range(10))
_N_SAMPLES = 300
_SNR = 2.0
_COVERAGE = 0.8
_ERROR_RATE = 0.1
_SCALE = 1.0

configs: list[ExperimentConfig] = []

for seed in _SEEDS:
    for mech in _MECHANISMS:
        for n_nodes in [10, 20]:
            edge_prob = 0.4

            # SoftPriorGES (no search-order guidance)
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=n_nodes, edge_prob=edge_prob,
                mechanism=mech, snr=_SNR,
                algorithm="SoftPriorGES",
                prior_mode="adjacency", prior_coverage=_COVERAGE,
                prior_error_rate=_ERROR_RATE,
                prior_scale=_SCALE, prior_scale_adaptive=False,
                prior_search_order=False,
                dag_seed=seed, prior_seed=seed,
            ))
            # SoftPriorGES with prior-guided search order
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=n_nodes, edge_prob=edge_prob,
                mechanism=mech, snr=_SNR,
                algorithm="SoftPriorGES",
                prior_mode="adjacency", prior_coverage=_COVERAGE,
                prior_error_rate=_ERROR_RATE,
                prior_scale=_SCALE, prior_scale_adaptive=False,
                prior_search_order=True,
                dag_seed=seed, prior_seed=seed,
            ))
            # GES (no prior) as reference baseline
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=n_nodes, edge_prob=edge_prob,
                mechanism=mech, snr=_SNR,
                algorithm="GES",
                prior_coverage=0.01, prior_error_rate=0.0,
                dag_seed=seed, prior_seed=seed,
            ))

print(f"Running {len(configs)} configs...\n")
df = run_sweep(configs, verbose=True)

csv_path = Path("data") / "prior_search_order_scale_sweep.csv"
df.to_csv(csv_path, index=False)
print(f"\n -> Saved to {csv_path}")

# Summary grouped by nodes × mechanism × prior_search_order
print("\n=== Summary by nodes × mechanism × algorithm × prior_search_order ===")
summary = df.groupby(
    ["n_nodes", "mechanism", "algorithm", "prior_search_order"]
).agg(
    mean_adjF1=("adjacency_f1", "mean"),
    std_adjF1=("adjacency_f1", "std"),
    mean_oriF1=("orientation_f1", "mean"),
    mean_SHD=("shd", "mean"),
    mean_edges=("n_estimated_edges", "mean"),
).round(3)
print(summary.to_string())
