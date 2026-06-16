"""Re-run Sachs validation sweep with bug-fixed SoftPriorGES."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import ExperimentConfig, run_sweep

_SEED = 7  # single seed as in original

configs: list[ExperimentConfig] = []

# Minimal prior coverage for algorithms that don't use priors (coverage must be > 0)
_TINY_COV = 0.01

# PC (no prior, default w_thr)
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="PC", snr=None, notears_w_threshold=0.3,
    prior_coverage=_TINY_COV, prior_error_rate=0.0,
    dag_seed=_SEED, prior_seed=_SEED,
))

# GES (no prior)
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="GES", snr=None, notears_w_threshold=0.3,
    prior_coverage=_TINY_COV, prior_error_rate=0.0,
    dag_seed=_SEED, prior_seed=_SEED,
))

# NOTEARS w_thr=0.0 (no prior)
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="NOTEARS", snr=None, notears_w_threshold=0.0,
    notears_auto_w_threshold=False,
    prior_coverage=_TINY_COV, prior_error_rate=0.0,
    dag_seed=_SEED, prior_seed=_SEED,
))

# NOTEARS w_thr=0.1 (no prior)
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="NOTEARS", snr=None, notears_w_threshold=0.1,
    notears_auto_w_threshold=False,
    prior_coverage=_TINY_COV, prior_error_rate=0.0,
    dag_seed=_SEED, prior_seed=_SEED,
))

# NOTEARS w_thr=0.3 (no prior)
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="NOTEARS", snr=None, notears_w_threshold=0.3,
    notears_auto_w_threshold=False,
    prior_coverage=_TINY_COV, prior_error_rate=0.0,
    dag_seed=_SEED, prior_seed=_SEED,
))

# SoftPriorGES w_thr=0.3, prior_scale=1.0, coverage=0.8, own seed
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="SoftPriorGES", snr=None, notears_w_threshold=0.3,
    prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
    prior_scale=1.0, prior_scale_adaptive=False,
    dag_seed=_SEED, prior_seed=_SEED,
))

# SoftPriorGES w_thr=0.3, prior_scale=5.0
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="SoftPriorGES", snr=None, notears_w_threshold=0.3,
    prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
    prior_scale=5.0, prior_scale_adaptive=False,
    dag_seed=_SEED, prior_seed=_SEED,
))

# SoftPriorGES w_thr=0.3, prior_coverage=0.5, prior_error=0.1
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="SoftPriorGES", snr=None, notears_w_threshold=0.3,
    prior_mode="adjacency", prior_coverage=0.5, prior_error_rate=0.1,
    prior_scale=1.0, prior_scale_adaptive=False,
    dag_seed=_SEED, prior_seed=_SEED,
))

# SoftPriorNOTEARS w_thr=0.0, prior_scale=1.0, coverage=0.8
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="SoftPriorNOTEARS", snr=None, notears_w_threshold=0.0,
    notears_auto_w_threshold=False,
    prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
    prior_scale=1.0, prior_scale_adaptive=False,
    dag_seed=_SEED, prior_seed=_SEED,
))

# SoftPriorNOTEARS w_thr=0.3, coverage=0.8
configs.append(ExperimentConfig(
    n_samples=853, n_nodes=11, mechanism="sachs",
    algorithm="SoftPriorNOTEARS", snr=None, notears_w_threshold=0.3,
    notears_auto_w_threshold=False,
    prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
    prior_scale=1.0, prior_scale_adaptive=False,
    dag_seed=_SEED, prior_seed=_SEED,
))



print(f"Running {len(configs)} Sachs configs...\n")
df = run_sweep(configs, verbose=True)

# Save
csv_path = Path("data") / "sachs_sweep_results.csv"
df.to_csv(csv_path, index=False)
print(f"\n -> Saved to {csv_path}")

# Print summary table
print("\n=== Sachs Results ===")
for _, row in df.iterrows():
    ok = "✓" if row["success"] else "✗"
    w = row.get("notears_w_threshold", "—")
    cov = row.get("prior_coverage", 0)
    err = row.get("prior_error_rate", 0)
    scale = row.get("prior_scale", 1.0)
    print(f"  {ok} {row['algorithm']:20s} w_thr={w!s:<4} cov={cov:.1f} err={err:.1f} "
          f"scale={scale!s:<4} adjF1={row['adjacency_f1']:.3f} "
          f"oriF1={row['orientation_f1']:.3f} SHD={row['shd']:>3} edges={row['n_estimated_edges']:>3}")

# Compute ensemble: SoftPriorGES + NOTEARS top-k edges
spg_row = df[df["algorithm"] == "SoftPriorGES"]
notears_row = df[(df["algorithm"] == "NOTEARS") & (df["notears_w_threshold"] == 0.0)]

if len(spg_row) > 0 and len(notears_row) > 0:
    # Load the actual adjacency matrices (we didn't save them, so estimate from metrics)
    # We need the ground truth. It's 17 edges.
    n_true = 17
    
    # Reconstruct SoftPriorGES performance
    spg_adjf1 = spg_row.iloc[0]["adjacency_f1"]
    spg_edges = int(spg_row.iloc[0]["n_estimated_edges"])
    nt_adjf1 = notears_row.iloc[0]["adjacency_f1"]
    nt_edges = int(notears_row.iloc[0]["n_estimated_edges"])
    
    print(f"\n=== Ensemble Approximation ===")
    print(f"  SoftPriorGES: adjF1={spg_adjf1:.3f}, {spg_edges} edges")
    print(f"  NOTEARS: adjF1={nt_adjf1:.3f}, {nt_edges} edges")
    print(f"  (Note: exact ensemble requires saved adjacency matrices)")
