"""Entry point for the causal discovery project.

Running this file executes a small demonstration sweep:
  - Two noise levels (clean and SNR=2)
  - All five algorithms
  - Results printed to stdout

For full parameter sweeps, import ``build_noise_sweep``,
``build_prior_quality_sweep``, and ``run_sweep`` from
``src.experiments.runner`` directly.
"""

from __future__ import annotations

from src.experiments.runner import (
	build_noise_sweep,
	run_sweep,
)

_ALL_ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]


def main() -> None:
	print("=== Causal Discovery Demo Sweep ===\n")

	configs = build_noise_sweep(
		snr_values=[None, 2.0],
		algorithms=_ALL_ALGORITHMS,  # type: ignore[arg-type]
		n_samples=300,
		n_nodes=5,
		edge_prob=0.4,
		prior_coverage=0.8,
		prior_error_rate=0.1,
		prior_scale=1.0,
		seeds=[7, 42],
	)

	df = run_sweep(configs, verbose=True)

	print("\n=== Summary (mean over seeds) ===")
	summary = (
		df[df["success"]]
		.groupby(["algorithm", "snr"])[["shd", "adjacency_f1", "orientation_f1"]]
		.mean()
		.round(3)
	)
	print(summary.to_string())


if __name__ == "__main__":
	main()

