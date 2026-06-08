"""Sweep over in-degree / out-degree caps for degree-bounded graphs.

Compares degree-bounded graphs at various (max_in_degree, max_out_degree)
settings against Erdős–Rényi and scale-free baselines at matched densities.

Usage:
    python run_degree_sweep.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import (
    ExperimentConfig,
    GraphType,
    run_sweep,
)

_OUTPUT_DIR = Path("data")
_ALL_ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
_SEEDS = list(range(10))
_PRIOR_COVERAGE = 0.8
_PRIOR_ERROR_RATE = 0.1

_N_NODES = 10
_N_SAMPLES = 300
_SNR = 2.0
_MECHANISM = "linear"
_EDGE_PROB = 0.4


def run_degree_sweep() -> pd.DataFrame:
    print("=" * 70)
    print("SWEEP: Degree cap sweep — (max_in_degree, max_out_degree)")
    print("=" * 70)

    degree_settings = [
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
    ]

    results: list[pd.DataFrame] = []

    # --- Degree-bounded: sweep over cap values ---
    for max_in, max_out in degree_settings:
        print(f"\n--- graph_type=degree_bounded  in_deg<={max_in}  out_deg<={max_out} ---")
        configs: list[ExperimentConfig] = []
        for seed in _SEEDS:
            for alg in _ALL_ALGORITHMS:
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES,
                    n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB,
                    graph_type="degree_bounded",
                    max_in_degree=max_in,
                    max_out_degree=max_out,
                    mechanism=_MECHANISM,
                    snr=_SNR,
                    algorithm=alg,
                    prior_mode="adjacency",
                    prior_coverage=_PRIOR_COVERAGE,
                    prior_error_rate=_PRIOR_ERROR_RATE,
                    dag_seed=seed,
                    prior_seed=seed * 1000 + round(_PRIOR_ERROR_RATE * 100),
                ))
        df = run_sweep(configs, verbose=True)
        results.append(df)

    # --- Baselines: ER and scale-free at the same edge_prob ---
    for gtype in ["erdos_renyi", "scale_free"]:
        print(f"\n--- graph_type={gtype} (baseline) ---")
        configs = []
        for seed in _SEEDS:
            for alg in _ALL_ALGORITHMS:
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES,
                    n_nodes=_N_NODES,
                    edge_prob=_EDGE_PROB,
                    graph_type=gtype,
                    mechanism=_MECHANISM,
                    snr=_SNR,
                    algorithm=alg,
                    prior_mode="adjacency",
                    prior_coverage=_PRIOR_COVERAGE,
                    prior_error_rate=_PRIOR_ERROR_RATE,
                    dag_seed=seed,
                    prior_seed=seed * 1000 + round(_PRIOR_ERROR_RATE * 100),
                ))
        df = run_sweep(configs, verbose=True)
        results.append(df)

    combined = pd.concat(results, ignore_index=True)
    csv_path = _OUTPUT_DIR / "degree_sweep_results.csv"
    combined.to_csv(csv_path, index=False)

    n_failed = len(combined[~combined["success"]])
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs, {n_failed} failed)")
    return combined


def print_summary(df: pd.DataFrame) -> None:
    success = df[df["success"]]
    n_failed = len(df) - len(success)
    print(f"\n  Degree sweep: {len(df)} runs, {n_failed} failed")

    if len(success) > 0:
        group_cols = ["algorithm", "graph_type"]
        if "max_in_degree" in success.columns:
            group_cols.append("max_in_degree")
        grouped = success.groupby(group_cols)
        avg = (
            grouped[["adjacency_f1", "orientation_f1", "n_true_edges"]]
            .mean()
            .round(3)
        )
        print(avg.to_string())


def main() -> None:
    t_start = time.time()
    df = run_degree_sweep()
    print_summary(df)
    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Total elapsed time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
