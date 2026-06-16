import pandas as pd

from src.experiments.runner import (
    build_noise_sweep,
    build_prior_quality_sweep,
    run_sweep,
)

_NOISE_SWEEP_CSV = "data/noise_sweep_results_fixed.csv"
_PRIOR_SWEEP_CSV = "data/prior_quality_sweep_results_fixed.csv"

_SEEDS = list(range(5))
_N_SAMPLES = 300
_N_NODES = 5
_EDGE_PROB = 0.4


_MECHANISMS = ["linear", "tanh", "quadratic", "cubic"]


def run_noise_sweep() -> None:
    print("=== Noise Sensitivity Sweep ===\n")
    dfs = []
    for mechanism in _MECHANISMS:
        print(f"\n--- Mechanism: {mechanism} ---")
        configs = build_noise_sweep(
            snr_values=[None, 2.0, 1.0],
            algorithms=["PC", "GES", "SoftPriorGES"],
            n_samples=_N_SAMPLES,
            n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB,
            mechanism=mechanism,
            prior_coverage=0.8,
            prior_error_rate=0.1,
            seeds=_SEEDS,
        )
        df = run_sweep(configs, verbose=True)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(_NOISE_SWEEP_CSV, index=False)
    print(f"\n -> Saved to {_NOISE_SWEEP_CSV} (all mechanisms combined)")


def run_prior_quality_sweep() -> None:
    print("\n\n=== Prior Quality Sweep (prior_scale=1.0, adaptive=False) ===\n")
    configs = build_prior_quality_sweep(
        error_rates=[0.0, 0.1, 0.3, 0.5],
        algorithms=["PC", "GES", "SoftPriorGES"],
        snr=2.0,
        n_samples=_N_SAMPLES,
        n_nodes=_N_NODES,
        edge_prob=_EDGE_PROB,
        mechanism="linear",
        prior_coverage=0.8,
        seeds=_SEEDS,
    )
    df = run_sweep(configs, verbose=True)
    df.to_csv(_PRIOR_SWEEP_CSV, index=False)
    print(f"\n -> Saved to {_PRIOR_SWEEP_CSV}")


_PRIOR_SCALE_SWEEP_CSV = "data/prior_quality_scale_sweep_results_fixed.csv"


def run_prior_scale_sweep() -> None:
    print("\n\n=== Prior Scale × Error Rate Sweep ===\n")
    dfs = []
    for scale in [1.0, 5.0, 10.0, 50.0]:
        print(f"\n--- Prior scale: {scale} ---")
        configs = build_prior_quality_sweep(
            error_rates=[0.0, 0.1, 0.3, 0.5],
            algorithms=["PC", "GES", "SoftPriorGES"],
            snr=2.0,
            n_samples=_N_SAMPLES,
            n_nodes=_N_NODES,
            edge_prob=_EDGE_PROB,
            mechanism="linear",
            prior_coverage=0.8,
            prior_scale=scale,
            prior_scale_adaptive=False,
            seeds=_SEEDS,
        )
        df = run_sweep(configs, verbose=True)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(_PRIOR_SCALE_SWEEP_CSV, index=False)
    print(f"\n -> Saved to {_PRIOR_SCALE_SWEEP_CSV}")


if __name__ == "__main__":
    run_noise_sweep()
    run_prior_scale_sweep()
