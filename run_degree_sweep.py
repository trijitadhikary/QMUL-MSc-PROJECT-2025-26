"""Sweep over in-degree / out-degree caps for degree-bounded graphs.

Compares degree-bounded graphs at various (max_in_degree, max_out_degree)
settings against Erdős–Rényi and scale-free baselines at matched densities.

Extensions over the original:
  - Asymmetric degree caps (e.g. in=1, out=4)
  - Degree-distribution comparison across graph types (reports variance,
    skew, max in/out degree per condition)

Usage:
    python run_degree_sweep.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import (
    ExperimentConfig,
    GraphType,
    run_sweep,
)
from src.generators.linear_gaussian import generate_linear_gaussian_dag_data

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


# ---------------------------------------------------------------------------
# Degree-distribution analysis (no algorithm runs)
# ---------------------------------------------------------------------------

def _make_config_kwargs(
    graph_type: str,
    edge_prob: float = _EDGE_PROB,
    max_in_degree: int | None = None,
    max_out_degree: int | None = None,
) -> dict:
    return dict(
        n_samples=_N_SAMPLES,
        n_nodes=_N_NODES,
        edge_prob=edge_prob,
        graph_type=graph_type,
        max_in_degree=max_in_degree,
        max_out_degree=max_out_degree,
        mechanism=_MECHANISM,
        snr=_SNR,
        algorithm="PC",
        prior_mode="adjacency",
        prior_coverage=_PRIOR_COVERAGE,
        prior_error_rate=_PRIOR_ERROR_RATE,
    )


def run_degree_distribution_analysis() -> pd.DataFrame:
    """Compare degree distributions across graph types without algorithm runs.

    Returns a DataFrame with one row per (graph_type, seed, in/out) pair
    giving descriptive statistics of the degree distribution.
    """
    print("=" * 70)
    print("DEGREE DISTRIBUTION ANALYSIS (no algorithm runs)")
    print("=" * 70)

    conditions: list[dict] = [
        # (label, graph_type, max_in, max_out)
        {"label": "ER", "graph_type": "erdos_renyi", "max_in": None, "max_out": None},
        {"label": "SF", "graph_type": "scale_free", "max_in": None, "max_out": None},
        {"label": "DB-(2,2)", "graph_type": "degree_bounded", "max_in": 2, "max_out": 2},
        {"label": "DB-(1,4)", "graph_type": "degree_bounded", "max_in": 1, "max_out": 4},
        {"label": "DB-(4,1)", "graph_type": "degree_bounded", "max_in": 4, "max_out": 1},
        {"label": "DB-(2,5)", "graph_type": "degree_bounded", "max_in": 2, "max_out": 5},
        {"label": "DB-(5,2)", "graph_type": "degree_bounded", "max_in": 5, "max_out": 2},
        {"label": "DB-(3,3)", "graph_type": "degree_bounded", "max_in": 3, "max_out": 3},
    ]

    rows: list[dict] = []
    for cond in conditions:
        for seed in _SEEDS:
            dataset = generate_linear_gaussian_dag_data(
                n_samples=_N_SAMPLES,
                n_nodes=_N_NODES,
                edge_prob=_EDGE_PROB,
                seed=seed,
                graph_type=cond["graph_type"],
                max_in_degree=cond["max_in"],
                max_out_degree=cond["max_out"],
            )
            adj = dataset.adjacency
            in_deg = adj.sum(axis=0)
            out_deg = adj.sum(axis=1)
            total_deg = in_deg + out_deg
            n_edges = adj.sum()

            rows.append({
                "label": cond["label"],
                "graph_type": cond["graph_type"],
                "max_in_degree": cond["max_in"],
                "max_out_degree": cond["max_out"],
                "seed": seed,
                "n_edges": n_edges,
                "in_deg_mean": float(in_deg.mean()),
                "in_deg_var": float(in_deg.var()),
                "in_deg_max": int(in_deg.max()),
                "in_deg_min": int(in_deg.min()),
                "out_deg_mean": float(out_deg.mean()),
                "out_deg_var": float(out_deg.var()),
                "out_deg_max": int(out_deg.max()),
                "out_deg_min": int(out_deg.min()),
                "total_deg_mean": float(total_deg.mean()),
                "total_deg_var": float(total_deg.var()),
                "total_deg_skew": float(pd.Series(total_deg).skew()),
                "total_deg_max": int(total_deg.max()),
            })

    df = pd.DataFrame(rows)
    csv_path = _OUTPUT_DIR / "degree_distribution_analysis.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n -> Saved to {csv_path}  ({len(df)} rows)")
    return df


def print_degree_distribution_summary(df: pd.DataFrame) -> None:
    """Print aggregate degree-distribution stats per condition."""
    grouped = df.groupby("label").agg({
        "n_edges": ["mean", "std"],
        "in_deg_mean": "mean",
        "in_deg_var": "mean",
        "in_deg_max": "max",
        "out_deg_mean": "mean",
        "out_deg_var": "mean",
        "out_deg_max": "max",
        "total_deg_var": "mean",
        "total_deg_skew": "mean",
        "total_deg_max": "max",
    }).round(3)

    print("\nDegree distribution summary (averaged across seeds):")
    print(grouped.to_string())
    print()


# ---------------------------------------------------------------------------
# Algorithm sweep over degree caps (symmetric + asymmetric)
# ---------------------------------------------------------------------------

def run_degree_sweep() -> pd.DataFrame:
    print("=" * 70)
    print("SWEEP: Degree cap sweep — (max_in_degree, max_out_degree)")
    print("=" * 70)

    degree_settings = [
        # Symmetric caps
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        # Asymmetric caps
        (1, 4),
        (2, 5),
        (4, 1),
        (5, 2),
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
            group_cols.extend(["max_in_degree", "max_out_degree"])
        grouped = success.groupby(group_cols)
        avg = (
            grouped[["adjacency_f1", "orientation_f1", "n_true_edges"]]
            .mean()
            .round(3)
        )
        print(avg.to_string())


def main() -> None:
    t_start = time.time()

    # Phase 1: degree-distribution analysis (fast — no algorithms)
    dist_df = run_degree_distribution_analysis()
    print_degree_distribution_summary(dist_df)

    # Phase 2: full algorithm sweep
    df = run_degree_sweep()
    print_summary(df)

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Total elapsed time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
