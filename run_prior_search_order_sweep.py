"""Sweep comparing SoftPriorGES with and without prior-guided search order.

Tests 5-node linear and tanh DAGs at SNR=2 with prior coverage=0.8,
across multiple seeds.  Each condition is run with prior_search_order
both True and False to isolate the effect of search-order guidance.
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
_N_NODES = 5
_EDGE_PROB = 0.4
_SNR = 2.0
_COVERAGE = 0.8
_ERROR_RATE = 0.1
_SCALE = 1.0

configs: list[ExperimentConfig] = []

for seed in _SEEDS:
    for mech in _MECHANISMS:
        # Baseline SoftPriorGES (no search-order guidance)
        configs.append(ExperimentConfig(
            n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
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
            n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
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
            n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
            mechanism=mech, snr=_SNR,
            algorithm="GES",
            prior_coverage=0.01, prior_error_rate=0.0,
            dag_seed=seed, prior_seed=seed,
        ))

print(f"Running {len(configs)} configs...\n")
df = run_sweep(configs, verbose=True)

csv_path = Path("data") / "prior_search_order_sweep.csv"
df.to_csv(csv_path, index=False)
print(f"\n -> Saved to {csv_path}")

# Print summary grouped by mechanism and prior_search_order
print("\n=== Summary by mechanism × prior_search_order ===")
summary = df.groupby(["mechanism", "algorithm", "prior_search_order"]).agg(
    mean_adjF1=("adjacency_f1", "mean"),
    std_adjF1=("adjacency_f1", "std"),
    mean_oriF1=("orientation_f1", "mean"),
    mean_SHD=("shd", "mean"),
    mean_edges=("n_estimated_edges", "mean"),
).round(3)
print(summary.to_string())

# Per-seed detail for the most interesting conditions
print("\n=== Per-seed detail (linear) ===")
lin = df[df["mechanism"] == "linear"]
for _, row in lin.iterrows():
    print(f"  seed={row['dag_seed']:>2}  "
          f"alg={row['algorithm']:15s}  "
          f"order={row['prior_search_order']!s:<5}  "
          f"adjF1={row['adjacency_f1']:.3f}  "
          f"oriF1={row['orientation_f1']:.3f}  "
          f"SHD={row['shd']:>2}  edges={row['n_estimated_edges']:>2}")

print("\n=== Per-seed detail (tanh) ===")
tn = df[df["mechanism"] == "tanh"]
for _, row in tn.iterrows():
    print(f"  seed={row['dag_seed']:>2}  "
          f"alg={row['algorithm']:15s}  "
          f"order={row['prior_search_order']!s:<5}  "
          f"adjF1={row['adjacency_f1']:.3f}  "
          f"oriF1={row['orientation_f1']:.3f}  "
          f"SHD={row['shd']:>2}  edges={row['n_estimated_edges']:>2}")
