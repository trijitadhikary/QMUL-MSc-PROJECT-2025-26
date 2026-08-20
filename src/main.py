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

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
	project_root = Path(__file__).resolve().parents[1]
	if str(project_root) not in sys.path:
		sys.path.insert(0, str(project_root))

from src.experiments.runner import (
	build_noise_sweep,
	run_sweep,
)

_ALL_ALGORITHMS = ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]
_SAVE_GENERATED_DATA = False
_GENERATED_DATA_DIR = "data/generated"


def _build_arg_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Run demo causal discovery sweep.")
	parser.add_argument(
		"-s",
		"--save-data",
		action="store_true",
		help="Save generated datasets and adjacency matrices as CSV files.",
	)
	parser.add_argument(
		"-o",
		"--output-dir",
		default=_GENERATED_DATA_DIR,
		help="Directory for generated CSV files when --save-data is enabled.",
	)
	return parser


def main(argv: list[str] | None = None) -> None:
	args = _build_arg_parser().parse_args(argv)

	print("=== Causal Discovery Demo Sweep ===\n")

	configs = build_noise_sweep(
		snr_values=[None, 2.0],
		algorithms=_ALL_ALGORITHMS,  # type: ignore[arg-type]
		n_samples=300,
		n_nodes=5,
		edge_prob=0.4,
		prior_coverage=0.8,
		prior_error_rate=0.1,
		seeds=[7, 42],
	)

	df = run_sweep(
		configs,
		verbose=True,
		save_generated_data=args.save_data or _SAVE_GENERATED_DATA,
		output_dir=args.output_dir,
	)

	if args.save_data or _SAVE_GENERATED_DATA:
		print(f"\nGenerated datasets saved to: {args.output_dir}")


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

