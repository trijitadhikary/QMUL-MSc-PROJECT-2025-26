# QMUL MSc Project 2025–26

**Improving Causal Discovery under Noisy Data and Partial Prior Knowledge**
Queen Mary University of London — supervised by Dr Anthony Constantinou

---

## Overview

This project investigates how causal discovery algorithms can be improved when
the observed data is noisy and partial prior knowledge about the causal structure
is available. The pipeline covers synthetic data generation, noise injection,
baseline algorithm wrappers, a novel soft-prior scoring framework, and a
parameterised experiment runner with structural evaluation metrics.

---

## Repository Structure

```
run_experiments.py               # Full experiment sweeps (noise sensitivity + prior quality)
src/
  main.py                        # Entry point — runs a demo parameter sweep
  generators/
    linear_gaussian.py           # Linear-Gaussian DAG SEM generator + noise injection
    nonlinear_gaussian.py        # Nonlinear SEM generator (tanh / quadratic / cubic)
    prior_knowledge.py           # Derives soft prior statements from ground-truth DAGs
  models/
    result.py                    # Shared AlgorithmResult output type
    pc.py                        # PC algorithm wrapper (causal-learn)
    ges.py                       # GES wrapper (causal-learn)
    notears.py                   # NOTEARS linear implementation from scratch
    soft_prior_notears.py        # Soft-prior-augmented NOTEARS (proposed method)
    soft_prior_ges.py            # Soft-prior greedy score search (proposed method)
    pc_experiment.py             # Legacy standalone PC experiment
  utils/
    metrics.py                   # Structural evaluation metrics (SHD, P/R/F1)
  experiments/
    runner.py                    # Experiment runner and parameter sweep builders
data/                            # Generated outputs & sweep results (CSV)
tests/                           # pytest test suite (102 tests, all passing)
```

---

## Implemented Components

### Data Generation

| Module | Description |
|---|---|
| `generators/linear_gaussian.py` | Generates random DAGs and samples from linear-Gaussian SEMs; supports additive and measurement noise injection (SNR-controlled or fixed scale) |
| `generators/nonlinear_gaussian.py` | Same DAG structure but with nonlinear mechanisms: `tanh`, sign-preserving `quadratic`, and `cubic` |
| `generators/prior_knowledge.py` | Samples prior statements (edge present/absent) from the ground-truth DAG with configurable coverage, error rate, and confidence scheme (`fixed`, `uniform_random`, `tiered`) |

### Algorithms

| Module | Algorithm | Notes |
|---|---|---|
| `models/pc.py` | PC (Peter-Clark) | Wraps causal-learn; Fisher-Z independence test |
| `models/ges.py` | GES (Greedy Equivalence Search) | Wraps causal-learn; local BIC score |
| `models/notears.py` | NOTEARS linear | Implemented from scratch; augmented Lagrangian with L1 regularisation |
| `models/soft_prior_notears.py` | **Soft-Prior NOTEARS** (proposed) | Adds per-edge penalty terms to the NOTEARS objective: attraction for claimed-present edges, repulsion for claimed-absent edges |
| `models/soft_prior_ges.py` | **Soft-Prior GES** (proposed) | Greedy DAG search with `S_total(G|D) = BIC(G|D) − prior_scale · Σ λ_ij · I[violated]` |

### Evaluation

| Module | Description |
|---|---|
| `utils/metrics.py` | `structural_hamming_distance`, adjacency precision/recall/F1, orientation precision/recall/F1; all unified in `compute_structural_metrics()` |

### Experiment Runner

| Module | Description |
|---|---|
| `experiments/runner.py` | `ExperimentConfig` + `RunResult` dataclasses; `run_single()` for end-to-end single runs with error capture; `run_sweep()` returning a `pd.DataFrame`; `build_noise_sweep()` and `build_prior_quality_sweep()` for parameterised grid sweeps |

The `ExperimentConfig` exposes tunable NOTEARS hyperparameters in addition to
the standard settings:

| Field | Default | Description |
|---|---|---|
| `notears_lambda1` | 0.1 | L1 sparsity on W |
| `notears_present_sharpness` | 2.0 | α in `exp(-α·w²)` for "present" prior penalty |
| `notears_w_threshold` | 0.3 | Post-processing: weights below this → 0 |

---

## Soft-Prior Scoring Framework

The proposed method augments any score-based causal discovery algorithm with a
soft penalty derived from partial prior knowledge:

$$S_\text{total}(G \mid D) = S(G \mid D) + \sum_{(i,j)} \lambda_{ij} \cdot \text{penalty}_{ij}(G)$$

- $\lambda_{ij} \in (0, 1]$ is the confidence in the prior statement for edge $i \to j$.
- For **present** priors (NOTEARS variant): $\text{penalty} = \lambda \cdot e^{-\alpha w^2}$ (smooth attraction toward non-zero weight).
- For **absent** priors (NOTEARS variant): $\text{penalty} = \lambda \cdot w^2$ (quadratic repulsion toward zero).
- For the GES variant, the penalty is a discrete indicator of constraint violation scaled by $\lambda_{ij}$.

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Dependencies

- `numpy`, `pandas` — data handling and numerical work
- `scipy`, `scikit-learn` — scientific and machine learning utilities
- `networkx` — graph operations
- `causal-learn` — PC and GES algorithms
- `pytest` — test runner

> **Note:** causal-learn's `LocalScoreFunction.py` contains a NumPy 2.x
> incompatibility (`float()` on a non-scalar matrix result). The fix has been
> applied to the local venv copy (`.venv/Lib/site-packages/causallearn/score/LocalScoreFunction.py`).

---

## Run

```powershell
# Demo sweep: 2 noise levels × 5 algorithms × 2 seeds (20 runs)
python -m src.main

# Demo sweep with data export
python -m src.main --save-data --output-dir data/generated

# Full experiment sweeps: noise sensitivity + prior quality (240 runs)
python run_experiments.py
```

### Experiment sweeps

`run_experiments.py` runs two parameterised sweeps:

- **Noise sensitivity** — 4 data mechanisms (linear, tanh, quadratic, cubic)
  × 3 SNR levels (clean, SNR=2, SNR=1) × 3 algorithms × 5 seeds = **180 runs**
- **Prior quality** — 4 prior error rates (0.0, 0.1, 0.3, 0.5) × 3 algorithms
  × 5 seeds = **60 runs**

Results are saved to `data/noise_sweep_results.csv` and
`data/prior_quality_sweep_results.csv`.

## Test

```powershell
pytest              # 102 tests, all passing
pytest tests/ -v    # verbose
```

---

## Test Coverage

| Test file | Tests | Coverage |
|---|---|---|
| `test_linear_gaussian.py` | 1 | Generator shapes and DAG validity |
| `test_noise_injection.py` | 10 | SNR mode, measurement mode, validation errors |
| `test_nonlinear_gaussian.py` | 13 | All 3 mechanisms, reproducibility, edge cases |
| `test_prior_knowledge.py` | 14 | Coverage, error rates, confidence schemes, matrix output |
| `test_metrics.py` | 13 | SHD, adjacency/orientation P/R/F1 |
| `test_baselines.py` | 15 | PC, GES, NOTEARS wrappers and output validation |
| `test_soft_prior_methods.py` | 14 | SoftPriorGES and SoftPriorNOTEARS |
| `test_runner.py` | 15 | Configs, single runs, sweep builders, DataFrame output |
| `test_main.py` | 4 | Smoke test for entry point |
| `test_pc_experiment.py` | 1 | Legacy PC experiment |
| **Total** | **102** | **All passing** |

---

## Project Status

| Component | Status |
|---|---|
| Linear-Gaussian SEM generator | Complete |
| Noise injection (additive / measurement) | Complete |
| Nonlinear SEM generator | Complete |
| Prior knowledge generator | Complete |
| Structural evaluation metrics | Complete |
| PC baseline wrapper | Complete |
| GES baseline wrapper | Complete |
| NOTEARS (from scratch) | Complete |
| Soft-Prior NOTEARS (proposed method) | Complete |
| Soft-Prior GES (proposed method) | Complete |
| Experiment runner + sweep builders | Complete |
| Full test suite (102 tests) | Complete |
| `run_experiments.py` sweep script | Complete |
| Experimental evaluation / results analysis | In progress |

