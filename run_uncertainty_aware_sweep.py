"""Sweep: uncertainty-aware SoftPriorGES with bootstrap-estimated confidences.

Tests whether replacing the fixed prior-grammar penalty_weight with
data-driven bootstrap frequencies improves structural recovery.

Design: 4 algorithms × 3 mechanisms × 3 SNR × 5 seeds × 2 bootstrap modes
= 360 runs.
"""

from src.experiments.runner import ExperimentConfig, run_sweep

_ALGORITHMS = ["SoftPriorGES"]
_MECHANISMS = ["linear", "tanh", "quadratic"]
_SNR_VALUES = [None, 2.0, 1.0]
_SEEDS = list(range(5))

_N_SAMPLES = 300
_N_NODES = 5
_EDGE_PROB = 0.4

configs: list[ExperimentConfig] = []

for seed in _SEEDS:
    for mech in _MECHANISMS:
        for snr in _SNR_VALUES:
            # Baseline: standard SoftPriorGES (no bootstrap confidence)
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                mechanism=mech, snr=snr,
                algorithm="SoftPriorGES",
                prior_mode="adjacency", prior_coverage=0.8,
                prior_error_rate=0.1,
                prior_scale=1.0, prior_scale_adaptive=False,
                prior_confidence_scheme="fixed",
                prior_per_edge_scale_scheme=None,
                use_confidence_as_scale=False,
                use_bootstrap_confidence=False,
                dag_seed=seed, prior_seed=seed,
            ))
            # Treatment: SoftPriorGES with bootstrap confidence weights
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                mechanism=mech, snr=snr,
                algorithm="SoftPriorGES",
                prior_mode="adjacency", prior_coverage=0.8,
                prior_error_rate=0.1,
                prior_scale=1.0, prior_scale_adaptive=False,
                prior_confidence_scheme="fixed",
                prior_per_edge_scale_scheme=None,
                use_confidence_as_scale=False,
                use_bootstrap_confidence=True,
                bootstrap_n_resamples=50,
                dag_seed=seed, prior_seed=seed,
            ))

print(f"=== Uncertainty-Aware Sweep: {len(configs)} runs ===\n")
result = run_sweep(configs, verbose=True)
result.to_csv("data/uncertainty_aware_sweep.csv", index=False)
print(f"\nResults saved to data/uncertainty_aware_sweep.csv")
print(f"Total runs: {len(result)}")

# Analysis
import pandas as pd
df = pd.read_csv("data/uncertainty_aware_sweep.csv")
print("\n=== Summary by mechanism × SNR × bootstrap ===")
summary = df.groupby(["mechanism", "snr", "use_bootstrap_confidence"]).agg(
    mean_adjF1=("adjacency_f1", "mean"),
    std_adjF1=("adjacency_f1", "std"),
    mean_oriF1=("orientation_f1", "mean"),
    mean_SHD=("shd", "mean"),
).round(4)
print(summary.to_string())

print("\n=== Overall: bootstrap=False vs True ===")
agg = df.groupby("use_bootstrap_confidence")[["adjacency_f1", "orientation_f1", "shd"]].agg(["mean", "std"]).round(4)
print(agg.to_string())

diff = df[df["use_bootstrap_confidence"] == True]["adjacency_f1"].mean() - df[df["use_bootstrap_confidence"] == False]["adjacency_f1"].mean()
print(f"\nΔ adjF1 (bootstrap - baseline): {diff:+.4f}")
