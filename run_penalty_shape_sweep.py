"""
Sweep: compare alternative penalty shapes for SoftPriorNOTEARS.

Runs SoftPriorNOTEARS with each of the four penalty shapes across
multiple prior_scale values, clean and noisy settings, and seeds.
"""

from src.experiments.runner import ExperimentConfig, run_sweep

SHAPES = ["exp", "1_minus_exp", "log1p", "l1"]
SCALES = [0.5, 1.0, 5.0]
SEEDS = [7, 8, 9]

configs: list[ExperimentConfig] = []
for seed in SEEDS:
    for shape in SHAPES:
        for scale in SCALES:
            configs.append(ExperimentConfig(
                n_samples=200,
                n_nodes=5,
                edge_prob=0.3,
                mechanism="linear",
                snr=2.0,
                algorithm="SoftPriorNOTEARS",
                prior_mode="orientation",
                prior_coverage=0.8,
                prior_error_rate=0.0,
                prior_scale=scale,
                notears_present_penalty_shape=shape,
                dag_seed=seed,
                prior_seed=seed,
            ))

print(f"Total configs: {len(configs)}")
df = run_sweep(configs, verbose=True)
out = "data/penalty_shape_sweep_results.csv"
df.to_csv(out, index=False)
print(f"\nSaved to {out}")

# Summary
print("\n=== Summary by shape ===")
summary = df.groupby("notears_present_penalty_shape").agg(
    n=("orientation_f1", "count"),
    ori_f1=("orientation_f1", "mean"),
    adj_f1=("adjacency_f1", "mean"),
    shd=("shd", "mean"),
).round(4)
print(summary)

print("\n=== Summary by shape × prior_scale ===")
detail = df.groupby(["notears_present_penalty_shape", "prior_scale"]).agg(
    n=("orientation_f1", "count"),
    ori_f1=("orientation_f1", "mean"),
    adj_f1=("adjacency_f1", "mean"),
    shd=("shd", "mean"),
).round(4)
print(detail)
