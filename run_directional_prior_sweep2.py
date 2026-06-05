"""Follow-up: test directional priors with higher prior_scale values."""
from __future__ import annotations
import sys, time
from pathlib import Path
import pandas as pd

_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.experiments.runner import ExperimentConfig, run_sweep

_N_NODES = 10
_N_SAMPLES = 300
_EDGE_PROB = 0.4
_MECHANISM = "linear"
_SNR = 2.0
_SEEDS = list(range(10))
_OUTPUT_DIR = Path("data")
_LOG = _OUTPUT_DIR / "directional_prior_results2.md"

def build_configs():
    configs = []
    for alg in ["SoftPriorGES", "SoftPriorNOTEARS"]:
        # Baseline: adjacency mode
        for seed in _SEEDS:
            configs.append(ExperimentConfig(
                n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                prior_mode="adjacency", prior_coverage=0.8, prior_error_rate=0.0,
                prior_scale=1.0, notears_w_threshold=0.0,
                dag_seed=seed, prior_seed=seed,
            ))
        # Orientation mode with increasing prior_scale
        for pscale in [2.0, 5.0, 10.0]:
            for cov in [0.5, 0.8]:
                for seed in _SEEDS:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                        mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                        prior_mode="orientation", prior_coverage=cov, prior_error_rate=0.0,
                        prior_scale=pscale, notears_w_threshold=0.0,
                        dag_seed=seed, prior_seed=seed,
                    ))
        # Orientation + asymmetric penalty
        for pscale in [5.0]:
            for cov in [0.8]:
                for seed in _SEEDS:
                    configs.append(ExperimentConfig(
                        n_samples=_N_SAMPLES, n_nodes=_N_NODES, edge_prob=_EDGE_PROB,
                        mechanism=_MECHANISM, snr=_SNR, algorithm=alg,
                        prior_mode="orientation", prior_coverage=cov, prior_error_rate=0.0,
                        prior_scale=pscale,
                        prior_present_penalty_scale=3.0,
                        prior_absent_penalty_scale=1.0,
                        notears_w_threshold=0.0,
                        dag_seed=seed, prior_seed=seed,
                    ))
    return configs

def main():
    configs = build_configs()
    print(f"Total configs: {len(configs)}")
    t0 = time.time()
    df = run_sweep(configs, verbose=True)
    elapsed = time.time() - t0

    # Save raw
    csv_path = _OUTPUT_DIR / "directional_prior_sweep2_results.csv"
    df.to_csv(csv_path, index=False)

    def make_label(row):
        parts = [f"mode={row['prior_mode']}"]
        parts.append(f"cov={row['prior_coverage']}")
        parts.append(f"scale={row['prior_scale']}")
        if row['prior_present_penalty_scale'] != 1.0 or row['prior_absent_penalty_scale'] != 1.0:
            parts.append(f"pres={row['prior_present_penalty_scale']}")
            parts.append(f"abs={row['prior_absent_penalty_scale']}")
        return ", ".join(parts)

    df["label"] = df.apply(make_label, axis=1)

    summary_adj = df.groupby(["algorithm", "label"])["adjacency_f1"].agg(["mean", "std"]).round(3)
    summary_ori = df.groupby(["algorithm", "label"])["orientation_f1"].agg(["mean", "std"]).round(3)

    with open(_LOG, "w", encoding="utf-8") as f:
        f.write("# Directional Prior Sweep 2 — Higher prior_scale\n\n")
        f.write(f"Run: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Settings: n_nodes={_N_NODES}, n_samples={_N_SAMPLES}, "
                f"mechanism={_MECHANISM}, snr={_SNR}, seeds={len(_SEEDS)}\n\n")
        f.write(f"Total: {len(df)} runs, {(~df['success']).sum()} failed, "
                f"{elapsed/60:.1f} min\n\n")

        f.write("## Orientation F1\n\n")
        f.write("| Algorithm | Label | mean | std |\n")
        f.write("|-----------|-------|------|-----|\n")
        for (alg, label), row in summary_ori.iterrows():
            f.write(f"| {alg} | {label} | {row['mean']} | {row['std']} |\n")

        f.write("\n## Adjacency F1\n\n")
        f.write("| Algorithm | Label | mean | std |\n")
        f.write("|-----------|-------|------|-----|\n")
        for (alg, label), row in summary_adj.iterrows():
            f.write(f"| {alg} | {label} | {row['mean']} | {row['std']} |\n")

        f.write("\n## Best vs Baseline\n\n")
        for alg in ["SoftPriorGES", "SoftPriorNOTEARS"]:
            sub = summary_ori.loc[alg]
            base = sub.iloc[0]
            best = sub.loc[sub["mean"].idxmax()]
            delta = best["mean"] - base["mean"]
            pct = (delta / base["mean"] * 100) if base["mean"] > 0 else 0
            f.write(f"- **{alg}**: baseline={base['mean']} -> best={best['mean']} "
                    f"(delta={delta:+.3f}, {pct:+.1f}%)\n")

    print(f"\nLogged to {_LOG}")
    print(summary_ori.to_string())

if __name__ == "__main__":
    main()
