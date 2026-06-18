"""Sweep comparing TwoStageHybrid against baselines on 10-node graphs.

Runs GES, SoftPriorGES, SoftPriorNOTEARS, and TwoStageHybrid on 10-node
linear and tanh graphs at SNR=2 with 10% prior error and 80% coverage.
"""

from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import numpy as np
import pandas as pd

from src.experiments.runner import ExperimentConfig, run_sweep

_MECHANISMS = ["linear", "tanh"]
_SEEDS = list(range(10))
_N_SAMPLES = 300
_N_NODES = 10
_EDGE_PROB = 0.4
_SNR = 2.0
_COVERAGE = 0.8
_ERROR_RATE = 0.1
_SCALE = 1.0

configs: list[ExperimentConfig] = []

for seed in _SEEDS:
    for mechanism in _MECHANISMS:
        for alg in ["GES", "SoftPriorGES", "SoftPriorNOTEARS", "TwoStageHybrid"]:
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES,
                n_nodes=_N_NODES,
                edge_prob=_EDGE_PROB,
                mechanism=mechanism,  # type: ignore[arg-type]
                snr=_SNR,
                algorithm=alg,  # type: ignore[arg-type]
                prior_mode="adjacency",
                prior_coverage=_COVERAGE,
                prior_error_rate=_ERROR_RATE,
                prior_scale=_SCALE,
                prior_scale_adaptive=False,
                prior_search_order=(alg == "SoftPriorGES"),
                notears_lambda1=0.1,
                notears_w_threshold=0.3,
                notears_auto_w_threshold=True,
                dag_seed=seed,
                prior_seed=0,
            ))

df = run_sweep(configs, verbose=True)
df.to_csv("data/two_stage_hybrid_sweep.csv", index=False)

print("\n=== Summary: adjF1 / oriF1 (mean ± std) ===")
grouped = df.groupby(["mechanism", "algorithm"])
for (mech, alg), grp in grouped:
    adj = grp["adjacency_f1"]
    ori = grp["orientation_f1"]
    print(f"{mech:8s} {alg:20s}  adjF1={adj.mean():.3f}±{adj.std():.3f}  oriF1={ori.mean():.3f}±{ori.std():.3f}")
