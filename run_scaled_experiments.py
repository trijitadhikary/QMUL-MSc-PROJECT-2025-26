"""Scaled experiment sweeps for the causal discovery project.

Three sweeps mirroring the thesis "scale up" step:

1. Scale sweep  — 10, 15, 20 nodes × [linear, tanh] × all 5 algos × 3 SNR × 10 seeds
2. Noise sweep  — 10 nodes, finer SNR grid [None, 4, 2, 1, 0.5] × all 5 algos × 2 mechanisms × 10 seeds
3. Sample sweep — 10 nodes, n_samples [100, 300, 1000, 5000] × all 5 algos × SNR=2 × 10 seeds

Usage:
    python run_scaled_experiments.py                # run all sweeps
    python run_scaled_experiments.py --scale-only   # run only the scale sweep
    python run_scaled_experiments.py --noise-only   # run only the noise sweep
    python run_scaled_experiments.py --sample-only  # run only the sample sweep
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Ensure project root is on sys.path before any project imports.
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import (
    ExperimentConfig,
    build_noise_sweep,
    build_threshold_sweep,
    run_sweep,
)

# ---------------------------------------------------------------------------
# Shared sweep parameters
# ---------------------------------------------------------------------------

_ALL_ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
_SEEDS = list(range(10))
_EDGE_PROB = 0.4
_PRIOR_COVERAGE = 0.8
_PRIOR_ERROR_RATE = 0.1

_OUTPUT_DIR = Path("data")

# ---------------------------------------------------------------------------
# Sweep 1: Scale sweep — increasing number of nodes
# ---------------------------------------------------------------------------

def run_scale_sweep() -> pd.DataFrame:
    print("=" * 70)
    print("SWEEP 1: Scale sweep — 10 / 15 / 20 nodes")
    print("=" * 70)

    _NODE_SIZES = [10, 15, 20]
    _MECHANISMS = ["linear", "tanh"]
    _SNR_VALUES = [None, 2.0, 1.0]
    _N_SAMPLES = 300

    results: list[pd.DataFrame] = []
    for n_nodes in _NODE_SIZES:
        for mechanism in _MECHANISMS:
            print(f"\n--- n_nodes={n_nodes}, mechanism={mechanism} ---")
            configs = build_noise_sweep(
                snr_values=_SNR_VALUES,
                algorithms=_ALL_ALGORITHMS,
                n_samples=_N_SAMPLES,
                n_nodes=n_nodes,
                edge_prob=_EDGE_PROB,
                mechanism=mechanism,
                prior_coverage=_PRIOR_COVERAGE,
                prior_error_rate=_PRIOR_ERROR_RATE,
                seeds=_SEEDS,
            )
            df = run_sweep(configs, verbose=True)
            results.append(df)

        combined = pd.concat(results, ignore_index=True)
        csv_path = _OUTPUT_DIR / "scale_sweep_results.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs)")
    return combined


# ---------------------------------------------------------------------------
# Sweep 2: Finer noise grid
# ---------------------------------------------------------------------------

def run_noise_sweep_fine() -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SWEEP 2: Finer noise sensitivity sweep")
    print("=" * 70)

    _SNR_VALUES = [None, 4.0, 2.0, 1.0, 0.5]
    _MECHANISMS = ["linear", "tanh"]
    _N_NODES = 10
    _N_SAMPLES = 300

    results: list[pd.DataFrame] = []
    for mechanism in _MECHANISMS:
        print(f"\n--- mechanism={mechanism} ---")
        configs = build_noise_sweep(
            snr_values=_SNR_VALUES,
            algorithms=_ALL_ALGORITHMS,
            n_samples=_N_SAMPLES,
            n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB,
            mechanism=mechanism,
            prior_coverage=_PRIOR_COVERAGE,
            prior_error_rate=_PRIOR_ERROR_RATE,
            seeds=_SEEDS,
        )
        df = run_sweep(configs, verbose=True)
        results.append(df)

    combined = pd.concat(results, ignore_index=True)
    csv_path = _OUTPUT_DIR / "noise_fine_sweep_results.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs)")
    return combined


# ---------------------------------------------------------------------------
# Sweep 3: Sample size sweep
# ---------------------------------------------------------------------------

def run_sample_sweep() -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SWEEP 3: Sample size sweep — 100 / 300 / 1000 / 5000 samples")
    print("=" * 70)

    _SAMPLE_SIZES = [100, 300, 1000, 5000]
    _N_NODES = 10
    _MECHANISM = "linear"
    _SNR = 2.0

    results: list[pd.DataFrame] = []
    for n_samples in _SAMPLE_SIZES:
        print(f"\n--- n_samples={n_samples} ---")
        configs = build_noise_sweep(
            snr_values=[_SNR],
            algorithms=_ALL_ALGORITHMS,
            n_samples=n_samples,
            n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB,
            mechanism=_MECHANISM,
            prior_coverage=_PRIOR_COVERAGE,
            prior_error_rate=_PRIOR_ERROR_RATE,
            seeds=_SEEDS,
        )
        df = run_sweep(configs, verbose=True)
        results.append(df)

    combined = pd.concat(results, ignore_index=True)
    csv_path = _OUTPUT_DIR / "sample_sweep_results.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs)")
    return combined


# ---------------------------------------------------------------------------
# Sweep 4: Threshold sweep — w_threshold optimisation for NOTEARS
# ---------------------------------------------------------------------------

def run_threshold_sweep() -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("SWEEP 4: Threshold sweep — w_threshold for NOTEARS")
    print("=" * 70)

    _THRESHOLD_VALUES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]
    _THRESHOLD_ALGOS = ["NOTEARS", "SoftPriorNOTEARS"]
    _N_NODES = 10
    _N_SAMPLES = 300
    _MECHANISMS = ["linear", "tanh"]
    _SNR = 2.0

    results: list[pd.DataFrame] = []
    for mechanism in _MECHANISMS:
        print(f"\n--- mechanism={mechanism} ---")
        configs = build_threshold_sweep(
            threshold_values=_THRESHOLD_VALUES,
            algorithms=_THRESHOLD_ALGOS,
            snr=_SNR,
            n_samples=_N_SAMPLES,
            n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB,
            mechanism=mechanism,
            prior_coverage=_PRIOR_COVERAGE,
            prior_error_rate=_PRIOR_ERROR_RATE,
            seeds=_SEEDS,
        )
        df = run_sweep(configs, verbose=True)
        results.append(df)

    combined = pd.concat(results, ignore_index=True)
    csv_path = _OUTPUT_DIR / "threshold_sweep_results.csv"
    combined.to_csv(csv_path, index=False)
    print(f"\n -> Saved to {csv_path}  ({len(combined)} runs)")
    return combined


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame, title: str) -> None:
    success = df[df["success"]]
    n_failed = len(df) - len(success)
    print(f"\n  {title}: {len(df)} runs, {n_failed} failed")

    if len(success) > 0:
        grouped = (
            success.groupby(["algorithm", "n_nodes", "snr"])
            if "n_nodes" in success.columns
            else success.groupby(["algorithm", "snr"])
        )
        avg = (
            grouped[["adjacency_f1", "orientation_f1"]]
            .mean()
            .round(3)
        )
        print(avg.to_string())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run scaled causal discovery experiment sweeps.",
    )
    p.add_argument("--scale-only", action="store_true", help="Run only the scale sweep")
    p.add_argument("--noise-only", action="store_true", help="Run only the fine noise sweep")
    p.add_argument("--sample-only", action="store_true", help="Run only the sample size sweep")
    p.add_argument("--threshold-only", action="store_true", help="Run only the threshold sweep")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    t_start = time.time()

    run_scale = not any([args.scale_only, args.noise_only, args.sample_only, args.threshold_only])
    if run_scale or args.scale_only:
        df1 = run_scale_sweep()
        print_summary(df1, "Scale sweep")

    if run_scale or args.noise_only:
        df2 = run_noise_sweep_fine()
        print_summary(df2, "Fine noise sweep")

    if run_scale or args.sample_only:
        df3 = run_sample_sweep()
        print_summary(df3, "Sample size sweep")

    if run_scale or args.threshold_only:
        df4 = run_threshold_sweep()
        print_summary(df4, "Threshold sweep")

    elapsed = time.time() - t_start
    print(f"\n{'=' * 70}")
    print(f"Total elapsed time: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
