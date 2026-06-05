"""
Sweep: compare additive vs multiplicative prior penalty modes.

Compares additive (baseline) and multiplicative SoftPriorNOTEARS across
multiple prior_scale values with orientation priors.
"""

from src.experiments.runner import ExperimentConfig, run_sweep

SEEDS = [7, 8, 9]

configs: list[ExperimentConfig] = []

# Additive baseline
for seed in SEEDS:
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
        prior_scale=1.0,
        notears_prior_penalty_mode="additive",
        dag_seed=seed,
        prior_seed=seed,
    ))

# Multiplicative sweep over prior_scale
MULT_SCALES = [0.25, 0.5, 0.75, 0.9, 1.0, 2.0, 5.0]
for seed in SEEDS:
    for scale in MULT_SCALES:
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
            notears_prior_penalty_mode="multiplicative",
            dag_seed=seed,
            prior_seed=seed,
        ))

print(f"Total configs: {len(configs)}")
df = run_sweep(configs, verbose=True)
out = "data/multiplicative_sweep_results.csv"
df.to_csv(out, index=False)
print(f"\nSaved to {out}")

# Summary by mode × scale
df["label"] = df["notears_prior_penalty_mode"] + "(" + df["prior_scale"].astype(str) + ")"

print("\n=== Summary by mode × prior_scale ===")
summary = df.groupby(["notears_prior_penalty_mode", "prior_scale"]).agg(
    n=("orientation_f1", "count"),
    ori_f1=("orientation_f1", "mean"),
    adj_f1=("adjacency_f1", "mean"),
    shd=("shd", "mean"),
).round(4)
print(summary)

print("\n=== Per-seed detail ===")
detail = df.pivot_table(
    index=["notears_prior_penalty_mode", "prior_scale"],
    columns="dag_seed",
    values="orientation_f1",
    aggfunc="first",
).round(3)
print(detail)
