"""Sweep: test directional priors (orientation mode) against adjacency mode.

Compares orientation F1 across prior modes, coverage levels, and asymmetric
penalty scales to see if directional priors improve orientation recovery.

Usage:
    python run_directional_prior_sweep.py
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

from src.experiments.runner import ExperimentConfig, run_sweep

# ---------------------------------------------------------------------------
# Sweep parameters
# ---------------------------------------------------------------------------

_N_NODES = 10
_N_SAMPLES = 300
_EDGE_PROB = 0.4
_MECHANISM = "linear"
_SNR = 2.0
_SEEDS = list(range(10))
_ALGORITHMS = ["SoftPriorGES", "SoftPriorNOTEARS"]

_OUTPUT_DIR = Path("data")
_LOG_PATH = Path("data/directional_prior_results.md")

# ---------------------------------------------------------------------------
# Build configs
# ---------------------------------------------------------------------------

def build_configs() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []

    # --- 1. Baseline: adjacency mode, full coverage ---
    for alg in _ALGORITHMS:
        for seed in _SEEDS:
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
                prior_scale=1.0, notears_w_threshold=0.0,
                dag_seed=seed, prior_seed=seed,
            ))

    # --- 2. Orientation mode, varying coverage ---
    for coverage in [0.3, 0.5, 0.8, 1.0]:
        for alg in _ALGORITHMS:
            for seed in _SEEDS:
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                    mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                    prior_mode="orientation", prior_coverage=coverage, prior_error_rate=0.0,
                    prior_scale=1.0, notears_w_threshold=0.0,
                    dag_seed=seed, prior_seed=seed,
                ))

    # --- 3. Orientation mode + asymmetric penalty (present weighted more) ---
    for coverage in [0.5, 0.8]:
        for alg in _ALGORITHMS:
            for seed in _SEEDS:
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                    mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                    prior_mode="orientation", prior_coverage=coverage, prior_error_rate=0.0,
                    prior_scale=1.0,
                    prior_present_penalty_scale=2.0,
                    prior_absent_penalty_scale=1.0,
                    notears_w_threshold=0.0,
                    dag_seed=seed, prior_seed=seed,
                ))

    # --- 4. Orientation mode + noise in priors (error_rate=0.1) ---
    for coverage in [0.8]:
        for alg in _ALGORITHMS:
            for seed in _SEEDS:
                configs.append(ExperimentConfig(
                    n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                    mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                    prior_mode="orientation", prior_coverage=coverage, prior_error_rate=0.1,
                    prior_scale=1.0, notears_w_threshold=0.0,
                    dag_seed=seed, prior_seed=seed,
                ))

    return configs


# ---------------------------------------------------------------------------
# Run & log
# ---------------------------------------------------------------------------

def main() -> None:
    configs = build_configs()
    print(f"Total configs: {len(configs)}")
    t0 = time.time()
    df = run_sweep(configs, verbose=True)
    elapsed = time.time() - t0

    # Compute summary groups
    df["experiment"] = "directional_prior_sweep"

    # Add a descriptive label for each config variant
    def make_label(row):
        parts = [f"mode={row['prior_mode']}"]
        if row["prior_mode"] == "orientation":
            parts.append(f"cov={row['prior_coverage']}")
            if row["prior_error_rate"] > 0:
                parts.append(f"err={row['prior_error_rate']}")
            if row["prior_present_penalty_scale"] != 1.0 or row["prior_absent_penalty_scale"] != 1.0:
                parts.append(f"pres={row['prior_present_penalty_scale']}")
                parts.append(f"abs={row['prior_absent_penalty_scale']}")
        else:
            parts.append(f"cov={row['prior_coverage']}")
        return ", ".join(parts)

    df["label"] = df.apply(make_label, axis=1)

    # Summary
    summary_adj = df.groupby(["algorithm", "label"])["adjacency_f1"].agg(["mean", "std"]).round(3)
    summary_ori = df.groupby(["algorithm", "label"])["orientation_f1"].agg(["mean", "std"]).round(3)

    # Save raw data first
    csv_path = _OUTPUT_DIR / "directional_prior_sweep_results.csv"
    df.to_csv(csv_path, index=False)

    # Write log (ASCII-safe)
    log = _LOG_PATH
    log.parent.mkdir(parents=True, exist_ok=True)

    with open(log, "w", encoding="utf-8") as f:
        f.write("# Directional Prior Sweep Results\n\n")
        f.write(f"Run: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Settings: n_nodes={_N_NODES}, n_samples={_N_SAMPLES}, "
                f"mechanism={_MECHANISM}, snr={_SNR}, seeds={len(_SEEDS)}\n\n")
        f.write(f"Total runs: {len(df)}, failed: {(~df['success']).sum()}, "
                f"elapsed: {elapsed/60:.1f} min\n\n")

        f.write("## Adjacency F1\n\n")
        f.write("| Algorithm | Label | mean | std |\n")
        f.write("|-----------|-------|------|-----|\n")
        for (alg, label), row in summary_adj.iterrows():
            f.write(f"| {alg} | {label} | {row['mean']} | {row['std']} |\n")

        f.write("\n## Orientation F1 (key metric)\n\n")
        f.write("| Algorithm | Label | mean | std |\n")
        f.write("|-----------|-------|------|-----|\n")
        for (alg, label), row in summary_ori.iterrows():
            f.write(f"| {alg} | {label} | {row['mean']} | {row['std']} |\n")

        f.write("\n## Best orientation F1 per algorithm\n\n")
        for alg in _ALGORITHMS:
            sub = summary_ori.loc[alg]
            best = sub.loc[sub["mean"].idxmax()]
            f.write(f"- **{alg}**: best = {best['mean']} +/- {best['std']}  "
                    f"(`{best.name}`)\n")

        # Compare best orientation vs baseline adjacency mode
        f.write("\n## vs. Baseline (adjacency mode)\n\n")
        for alg in _ALGORITHMS:
            base = summary_ori.loc[alg].loc[summary_ori.loc[alg].index[0]]
            best = summary_ori.loc[alg].loc[summary_ori.loc[alg]["mean"].idxmax()]
            delta = best["mean"] - base["mean"]
            pct = (delta / base["mean"] * 100) if base["mean"] > 0 else float("inf")
            f.write(f"- **{alg}**: baseline ori F1 = {base['mean']} -> "
                    f"best directional = {best['mean']} "
                    f"(delta = {delta:+.3f}, {pct:+.1f}%)\n")

    print(f"\nResults logged to {log}")
    print(summary_ori.to_string())


if __name__ == "__main__":
    main()
