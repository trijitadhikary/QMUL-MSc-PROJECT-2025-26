"""Density and topology sweeps for the causal discovery project.

Two sweeps:

1. Density sweep — edge_prob ∈ {0.2, 0.3, 0.4, 0.5, 0.6}
   10 nodes, SNR=2, linear, all 5 algorithms, 10 seeds.
   Tests how graph density affects adjacency / orientation recovery.

2. Topology comparison — Erdős–Rényi vs scale-free vs degree-bounded
   at matched densities (edge_prob ∈ {0.2, 0.4, 0.6}),
   10 nodes, SNR=2, all 5 algorithms, 10 seeds.
   Tests whether graph topology structure matters beyond density.

Usage:
    python run_density_sweep.py                 # run both sweeps
    python run_density_sweep.py --density-only  # run only the density sweep
    python run_density_sweep.py --topology-only # run only the topology sweep
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import (
    GraphType,
    build_density_sweep,
    run_sweep,
)

_OUTPUT_DIR = Path("data")
_ALL_ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
_SEEDS = list(range(10))
_PRIOR_COVERAGE = 0.8
_PRIOR_ERROR_RATE = 0.1


# ---------------------------------------------------------------------------
# Sweep 1: Density sweep — varying edge_prob
# ---------------------------------------------------------------------------

def run_density_sweep() -> pd.DataFrame:
    print("=" * 70)
    print("SWEEP 1: Density sweep — edge_prob in {0.2, 0.3, 0.4, 0.5, 0.6}")
    print("=" * 70)

    _EDGE_PROBS = [0.2, 0.3, 0.4, 0.5, 0.6]
    _N_NODES = 10
    _N_SAMPLES = 300
    _SNR = 2.0
    _MECHANISM = "linear"

    configs = build_density_sweep(
        edge_prob_values=_EDGE_PROBS,
        algorithms=_ALL_ALGORITHMS,
        snr=_SNR,
        n_samples=_N_SAMPLES,
        n_nodes=_N_NODES,
        mechanism=_MECHANISM,
        prior_coverage=_PRIOR_COVERAGE,
        prior_error_rate=_PRIOR_ERROR_RATE,
        seeds=_SEEDS,
    )

    df = run_sweep(configs, verbose=True)
    csv_path = _OUTPUT_DIR / "density_sweep_results.csv"
    df.to_csv(csv_path, index=False)

    n_failed = len(df[~df["success"]])
    print(f"\n -> Saved to {csv_path}  ({len(df)} runs, {n_failed} failed)")
    return df


# ---------------------------------------------------------------------------
# Sweep 2: Topology comparison — ER vs scale-free vs degree-bounded
# ---------------------------------------------------------------------------

def run_topology_sweep() -> pd.DataFrame:
    print("=" * 70)
    print("SWEEP 2: Topology comparison - ER vs scale-free vs degree-bounded")
    print("=" * 70)

    _EDGE_PROBS = [0.2, 0.4, 0.6]
    _GRAPH_TYPES: list[GraphType] = ["erdos_renyi", "scale_free", "degree_bounded"]
    _N_NODES = 10
    _N_SAMPLES = 300
    _SNR = 2.0
    _MECHANISM = "linear"

    results: list[pd.DataFrame] = []
    for graph_type in _GRAPH_TYPES:
        print(f"\n--- graph_type={graph_type} ---")

        kwargs = dict(
            edge_prob_values=_EDGE_PROBS,
            algorithms=_ALL_ALGORITHMS,
            snr=_SNR,
            n_samples=_N_SAMPLES,
            n_nodes=_N_NODES,
            mechanism=_MECHANISM,
            prior_coverage=_PRIOR_COVERAGE,
            prior_error_rate=_PRIOR_ERROR_RATE,
            seeds=_SEEDS,
            graph_type=graph_type,
        )

        # For degree_bounded, cap in/out degree at 3 to enforce sparsity.
        if graph_type == "degree_bounded":
            kwargs["max_in_degree"] = 3
            kwargs["max_out_degree"] = 3

        configs = build_density_sweep(**kwargs)
        df = run_sweep(configs, verbose=True)
        results.append(df)

    combined = pd.concat(results, ignore_index=True)
    csv_path = _OUTPUT_DIR / "topology_sweep_results.csv"
    combined.to_csv(csv_path, index=False)

    n_failed = len(combined[~combined["success"]])
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs, {n_failed} failed)")
    return combined


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame, title: str) -> None:
    success = df[df["success"]]
    n_failed = len(df) - len(success)
    print(f"\n  {title}: {len(df)} runs, {n_failed} failed")

    if len(success) > 0:
        group_cols = ["algorithm", "edge_prob"]
        if "graph_type" in success.columns:
            group_cols.insert(0, "graph_type")
        grouped = success.groupby(group_cols)
        avg = (
            grouped[["adjacency_f1", "orientation_f1", "n_true_edges"]]
            .mean()
            .round(3)
        )
        print(avg.to_string())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run density and topology sweeps.",
    )
    p.add_argument("--density-only", action="store_true", help="Run only the density sweep")
    p.add_argument("--topology-only", action="store_true", help="Run only the topology sweep")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    t_start = time.time()

    run_both = not any([args.density_only, args.topology_only])

    if run_both or args.density_only:
        df1 = run_density_sweep()
        print_summary(df1, "Density sweep")

    if run_both or args.topology_only:
        df2 = run_topology_sweep()
        print_summary(df2, "Topology comparison")

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Total elapsed time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
