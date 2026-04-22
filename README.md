# QMUL-MSc-PROJECT-2025-26

Improving Causal Discovery under Noisy Data and Partial Prior Knowledge.

## Project Scaffold

Minimal Python scaffold for experimenting with causal discovery workflows.

## Structure

- `src/`: application code
- `src/generators/`: synthetic data generators
- `src/models/`: model and algorithm implementations
- `src/utils/`: shared helpers
- `data/`: local datasets and generated outputs
- `tests/`: test modules

Key starter modules:

- `src/generators/linear_gaussian.py`: random linear-Gaussian DAG data generator
- `src/models/pc_experiment.py`: baseline PC algorithm experiment with `causal-learn`

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dependencies

- `numpy`, `pandas`: data handling and numerical work
- `scipy`, `scikit-learn`: scientific and machine learning utilities
- `networkx`: graph operations
- `causal-learn`: causal discovery algorithms
- `pytest`: test runner

## Run

```powershell
python -m src.main
```

## Test

```powershell
pytest
```

## Run Baseline Experiment

```powershell
python -m src.models.pc_experiment
```

## Next Implementation Targets

- Add synthetic data generators under `src/generators/`
- Add causal discovery pipelines under `src/models/`
- Add reusable utilities under `src/utils/`
*** Update File: c:\TrijitPG\project\causal-discovery-project\tests\__init__.py

