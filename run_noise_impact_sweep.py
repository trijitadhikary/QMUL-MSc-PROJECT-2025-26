"""Noise impact sweep: clean vs SNR=2 vs SNR=1 vs SNR=0.5 for all algorithms."""
from __future__ import annotations

import time
import pandas as pd
import numpy as np
from src.experiments.runner import ExperimentConfig, run_sweep

ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
SNR_VALUES = [None, 2.0, 1.0, 0.5]  # None = clean (no injected noise)
SEEDS = list(range(10))
N_SAMPLES = 300
N_NODES = 10
EDGE_PROB = 0.3

def build_noise_impact_sweep() -> list[ExperimentConfig]:
    configs: list[ExperimentConfig] = []
    for seed in SEEDS:
        for snr in SNR_VALUES:
            for algo in ALGORITHMS:
                config = ExperimentConfig(
                    n_samples=N_SAMPLES,
                    n_nodes=N_NODES,
                    edge_prob=EDGE_PROB,
                    algorithm=algo,
                    snr=snr,
                    dag_seed=seed,
                    prior_coverage=0.8,
                    prior_error_rate=0.1,
                )
                configs.append(config)
    return configs

def print_table(df: pd.DataFrame) -> None:
    """Print the noise impact table with adjacency F1 + Δ."""
    clean = df[df["snr"].isna()].groupby("algorithm").agg(
        clean_adj_f1=("adjacency_f1", "mean")
    ).reset_index()

    rows = []
    for snr in [2.0, 1.0, 0.5]:
        noisy = df[df["snr"] == snr].groupby("algorithm").agg(
            adj_f1=("adjacency_f1", "mean"),
            ori_f1=("orientation_f1", "mean"),
        ).reset_index()
        noisy = noisy.merge(clean, on="algorithm")
        noisy["delta"] = noisy["adj_f1"] - noisy["clean_adj_f1"]
        noisy["snr"] = snr
        rows.append(noisy)

    summary = pd.concat(rows, ignore_index=True)

    print(f"\n{'='*80}")
    print(f"  Noise Impact — Adjacency F1")
    print(f"  n_nodes={N_NODES}, edge_prob={EDGE_PROB}, n_samples={N_SAMPLES}")
    print(f"  n_seeds={len(SEEDS)} per condition")
    print(f"{'='*80}")
    print()

    header = f"{'Algorithm':<20} {'SNR':<6} {'Adj F1':<8} {'Clean F1':<10} {'Δ':<8} {'Ori F1':<8}"
    print(header)
    print("-" * len(header))

    for algo in ALGORITHMS:
        algo_rows = summary[summary["algorithm"] == algo]
        clean_val = clean[clean["algorithm"] == algo]["clean_adj_f1"].values[0]
        first = True
        for _, r in algo_rows.iterrows():
            label = algo if first else ""
            sign = "" if r["delta"] >= 0 else ""
            print(f"{label:<20} {r['snr']:<6} {r['adj_f1']:<8.3f} {clean_val:<10.3f} {sign}{r['delta']:<8.3f} {r['ori_f1']:<8.3f}")
            first = False

    # Also print orientation delta summary
    print(f"\n{'='*80}")
    print(f"  Orientation F1 Summary")
    print(f"{'='*80}")
    print()
    ori_header = f"{'Algorithm':<20} {'Clean':<8} {'SNR=2':<8} {'SNR=1':<8} {'SNR=0.5':<8}"
    print(ori_header)
    print("-" * len(ori_header))
    for algo in ALGORITHMS:
        algo_rows = summary[summary["algorithm"] == algo]
        vals = [f"{clean[clean['algorithm']==algo]['clean_adj_f1'].values[0]:.3f}"]
        for _, r in algo_rows.iterrows():
            vals.append(f"{r['ori_f1']:.3f}")
        # Get orientation for clean
        clean_ori = df[(df["algorithm"] == algo) & (df["snr"].isna())]["orientation_f1"].mean()
        ori_vals = [f"{clean_ori:.3f}"]
        for snr in [2.0, 1.0, 0.5]:
            ori_val = df[(df["algorithm"] == algo) & (df["snr"] == snr)]["orientation_f1"].mean()
            ori_vals.append(f"{ori_val:.3f}")
        print(f"{algo:<20} {'  '.join(ori_vals)}")

    print()
    return summary

if __name__ == "__main__":
    t0 = time.time()
    print(f"Building noise impact sweep: {len(ALGORITHMS)} algos × {len(SNR_VALUES)} SNR × {len(SEEDS)} seeds = {len(ALGORITHMS) * len(SNR_VALUES) * len(SEEDS)} runs")
    configs = build_noise_impact_sweep()
    print(f"Running...")
    df = run_sweep(configs, verbose=True)
    df.to_csv("data/noise_impact_results.csv", index=False)

    # Filter to successful runs only
    success_df = df[df["success"]].copy()
    print(f"\nSuccessful runs: {len(success_df)} / {len(df)}")

    print_table(success_df)
    print(f"Total time: {time.time() - t0:.1f}s")
