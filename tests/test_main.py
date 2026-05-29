"""Smoke test for the main entry point."""

import pandas as pd

from src.main import main


def test_main_runs_without_error() -> None:
	"""main() should complete without raising an exception."""
	main([])


def test_main_cli_flags_forwarded(monkeypatch) -> None:
	"""CLI flags should control optional data export settings."""
	captured: dict[str, object] = {}

	def _fake_build_noise_sweep(**kwargs):
		return ["dummy-config"]

	def _fake_run_sweep(configs, verbose, save_generated_data, output_dir):
		captured["configs"] = configs
		captured["verbose"] = verbose
		captured["save_generated_data"] = save_generated_data
		captured["output_dir"] = output_dir
		return pd.DataFrame(
			[
				{
					"success": True,
					"algorithm": "PC",
					"snr": None,
					"shd": 0,
					"adjacency_f1": 1.0,
					"orientation_f1": 1.0,
				}
			]
		)

	monkeypatch.setattr("src.main.build_noise_sweep", _fake_build_noise_sweep)
	monkeypatch.setattr("src.main.run_sweep", _fake_run_sweep)

	main(["--save-data", "--output-dir", "data/custom-export"])

	assert captured["configs"] == ["dummy-config"]
	assert captured["verbose"] is True
	assert captured["save_generated_data"] is True
	assert captured["output_dir"] == "data/custom-export"


def test_main_short_cli_flags_forwarded(monkeypatch) -> None:
	"""Short CLI aliases should behave the same as long flags."""
	captured: dict[str, object] = {}

	def _fake_build_noise_sweep(**kwargs):
		return ["dummy-config"]

	def _fake_run_sweep(configs, verbose, save_generated_data, output_dir):
		captured["configs"] = configs
		captured["verbose"] = verbose
		captured["save_generated_data"] = save_generated_data
		captured["output_dir"] = output_dir
		return pd.DataFrame(
			[
				{
					"success": True,
					"algorithm": "PC",
					"snr": None,
					"shd": 0,
					"adjacency_f1": 1.0,
					"orientation_f1": 1.0,
				}
			]
		)

	monkeypatch.setattr("src.main.build_noise_sweep", _fake_build_noise_sweep)
	monkeypatch.setattr("src.main.run_sweep", _fake_run_sweep)

	main(["-s", "-o", "data/short-export"])

	assert captured["configs"] == ["dummy-config"]
	assert captured["verbose"] is True
	assert captured["save_generated_data"] is True
	assert captured["output_dir"] == "data/short-export"