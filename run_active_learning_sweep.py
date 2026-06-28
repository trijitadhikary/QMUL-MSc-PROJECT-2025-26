"""Pilot sweep: active learning of priors vs. random selection.

Compares uncertainty-based active edge selection against random selection
across several budgets.  Each seed runs one active-learning trajectory
(iteratively label the most uncertain edge, re-run GES) and one random
trajectory.

Usage:
    python run_active_learning_sweep.py
"""

import numpy as np
import pandas as pd

from src.generators.linear_gaussian import generate_linear_gaussian_dag_data
from src.models.active_learning import (
    run_active_learning,
    run_random_baseline,
)

_SEEDS = list(range(5))
_N_SAMPLES = 500
_N_NODES = 5
_EDGE_PROB = 0.4
_BUDGETS = [1, 2, 3, 5, 10]
_N_BOOTSTRAPS = 10
_OUTPUT = "data/active_learning_sweep.csv"


def run_pilot() -> pd.DataFrame:
    """Run active vs. random comparison for each seed."""
    all_records: list[dict] = []

    for seed in _SEEDS:
        rng = np.random.default_rng(seed)
        dataset = generate_linear_gaussian_dag_data(
            n_samples=_N_SAMPLES, n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB, seed=int(rng.integers(0, 2**31)),
        )
        gt = dataset.adjacency

        # Active learning
        max_budget = max(_BUDGETS)
        active_records = run_active_learning(
            dataset, gt, budget=max_budget,
            n_bootstraps=_N_BOOTSTRAPS, seed=int(rng.integers(0, 2**31)),
        )
        for r in active_records:
            if r["budget"] in _BUDGETS:
                all_records.append({
                    "seed": seed, "method": "active",
                    "budget": r["budget"],
                    "adj_f1": r["adj_f1"], "ori_f1": r["ori_f1"],
                    "shd": r["shd"], "edge": r["edge"],
                    "true_present": r["true_present"],
                })

        # Random baseline (independent for each budget point)
        random_records = run_random_baseline(
            dataset, gt, budget=max_budget,
            seed=int(rng.integers(0, 2**31)),
        )
        for r in random_records:
            if r["budget"] in _BUDGETS:
                all_records.append({
                    "seed": seed, "method": "random",
                    "budget": r["budget"],
                    "adj_f1": r["adj_f1"], "ori_f1": r["ori_f1"],
                    "shd": r["shd"], "edge": r["edge"],
                    "true_present": r["true_present"],
                })

        print(f"Seed {seed} done — active budget={max_budget}, random budget={max_budget}")

    return pd.DataFrame(all_records)


if __name__ == "__main__":
    print("=== Active Learning Pilot Sweep ===")
    print(f"Seeds: {_SEEDS}, budgets: {_BUDGETS}, "
          f"n_bootstraps: {_N_BOOTSTRAPS}")
    print(f"n_samples={_N_SAMPLES}, n_nodes={_N_NODES}, "
          f"edge_prob={_EDGE_PROB}")
    print()

    df = run_pilot()
    df.to_csv(_OUTPUT, index=False)

    print(f"\nResults saved to {_OUTPUT}")
    print(f"Total runs: {len(df)}")

    # Print summary table
    print("\n=== Summary ===")
    print(f"{'Budget':>6} {'Active adjF1':>14} {'Random adjF1':>14} {'Δ':>8} "
          f"{'Active oriF1':>14} {'Random oriF1':>14}")
    print("-" * 72)
    for budget in sorted(df["budget"].unique()):
        sub = df[df["budget"] == budget]
        a = sub[sub["method"] == "active"]["adj_f1"].mean()
        r = sub[sub["method"] == "random"]["adj_f1"].mean()
        ao = sub[sub["method"] == "active"]["ori_f1"].mean()
        ro = sub[sub["method"] == "random"]["ori_f1"].mean()
        delta = a - r
        print(f"{budget:>6} {a:>14.4f} {r:>14.4f} {delta:>+8.4f} "
              f"{ao:>14.4f} {ro:>14.4f}")
