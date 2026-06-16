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
analyze_csvs.py                  # Utility: analyse experiment CSV results
analyze_noise_impact.py          # Noise impact analysis + thesis-ready LaTeX table
run_experiments.py               # Full experiment sweeps (noise sensitivity + prior quality)
run_scaled_experiments.py        # Scaled sweeps: node count, fine noise grid, sample size, thresholds
run_density_sweep.py             # Density and topology sweeps (ER vs scale-free vs degree-bounded)
run_directional_prior_sweep.py   # Sweep: orientation vs adjacency prior modes
run_directional_prior_sweep2.py  # Follow-up: higher prior_scale with directional priors
run_multiplicative_sweep.py      # Sweep: additive vs multiplicative prior penalty modes
run_noise_impact_sweep.py        # Noise impact: 5 algorithms × 4 SNR × 10 seeds
run_penalty_shape_sweep.py       # Sweep: alternative penalty shapes for SoftPriorNOTEARS
run_degree_sweep.py              # Sweep: in-degree / out-degree caps for degree-bounded graphs
src/
  main.py                        # Entry point — runs a demo parameter sweep
  generators/
    linear_gaussian.py           # Linear-Gaussian DAG SEM generator + noise injection
    nonlinear_gaussian.py        # Nonlinear SEM generator (tanh / quadratic / cubic)
    prior_knowledge.py           # Derives soft prior statements from ground-truth DAGs
    real_data.py                 # Real-world dataset loader (Sachs protein-signalling)
  models/
    result.py                    # Shared AlgorithmResult output type + causal-learn converter
    pc.py                        # PC algorithm wrapper (causal-learn)
    ges.py                       # GES wrapper (causal-learn)
    notears.py                   # NOTEARS linear implementation from scratch
    soft_prior_notears.py        # Soft-prior-augmented NOTEARS (proposed method)
    soft_prior_ges.py            # Soft-prior greedy score search (proposed method)
    pc_experiment.py             # Legacy standalone PC experiment
  utils/
    metrics.py                   # Structural evaluation metrics (SHD, P/R/F1)
    ensemble.py                  # Ensemble consensus: combine multiple algorithm outputs
  experiments/
    runner.py                    # Experiment runner and parameter sweep builders
data/                            # Generated outputs & sweep results (CSV)
tests/                           # pytest test suite (139 tests, all passing)
```

---

## Implemented Components

### Data Generation

| Module | Description |
|---|---|
| `generators/linear_gaussian.py` | Generates random DAGs and samples from linear-Gaussian SEMs; supports additive and measurement noise injection (SNR-controlled or fixed scale) |
| `generators/nonlinear_gaussian.py` | Same DAG structure but with nonlinear mechanisms: `tanh`, sign-preserving `quadratic`, and `cubic` |
| `generators/prior_knowledge.py` | Samples prior statements (edge present/absent) from the ground-truth DAG with configurable coverage, error rate, and confidence scheme (`fixed`, `uniform_random`, `tiered`). Supports two prior modes: `"adjacency"` (pairs from all directed pairs) and `"orientation"` (paired directional statements per true edge) |
| `generators/real_data.py` | Loads the Sachs protein-signalling network (Sachs et al., Science 2005) with consensus ground-truth DAG (11 nodes, 17 edges, 853 samples) |

### Algorithms

| Module | Algorithm | Notes |
|---|---|---|
| `models/pc.py` | PC (Peter-Clark) | Wraps causal-learn; Fisher-Z independence test |
| `models/ges.py` | GES (Greedy Equivalence Search) | Wraps causal-learn; local BIC score |
| `models/notears.py` | NOTEARS linear | Implemented from scratch; augmented Lagrangian with L1 regularisation. Optionally resolves 2-cycles via `orient_from_weights` |
| `models/soft_prior_notears.py` | **Soft-Prior NOTEARS** (proposed) | Adds per-edge penalty terms to the NOTEARS objective. Supports 4 penalty shapes (`exp`, `1_minus_exp`, `log1p`, `l1`), two penalty modes (`additive`, `multiplicative`), and asymmetric present/absent weighting |
| `models/soft_prior_ges.py` | **Soft-Prior GES** (proposed) | Greedy DAG search with `S_total(G|D) = BIC(G|D) − prior_scale · Σ λ_ij · I[violated]`. Supports asymmetric present/absent penalty scaling |

### Evaluation

| Module | Description |
|---|---|
| `utils/metrics.py` | `structural_hamming_distance`, adjacency precision/recall/F1, orientation precision/recall/F1; all unified in `compute_structural_metrics()` |

### Experiment Runner

| Module | Description |
|---|---|
| `experiments/runner.py` | `ExperimentConfig` + `RunResult` dataclasses; `run_single()` for end-to-end single runs with error capture; `run_sweep()` returning a `pd.DataFrame`; `build_noise_sweep()`, `build_prior_quality_sweep()`, and `build_threshold_sweep()` for parameterised grid sweeps |

The `ExperimentConfig` exposes many tunable parameters:

| Field | Default | Description |
|---|---|---|
| `graph_type` | `"erdos_renyi"` | DAG topology: `"erdos_renyi"`, `"scale_free"`, or `"degree_bounded"` |
| `max_in_degree` | `None` | Max in-degree per node (only for `degree_bounded` graphs) |
| `max_out_degree` | `None` | Max out-degree per node (only for `degree_bounded` graphs) |
| `prior_mode` | `"adjacency"` | Prior generation mode: `"adjacency"` (all directed pairs) or `"orientation"` (paired directional statements) |
| `prior_coverage` | 1.0 | Fraction of pairs/edges with a prior statement |
| `prior_error_rate` | 0.0 | Fraction of deliberately incorrect prior statements |
| `prior_confidence_scheme` | `"fixed"` | How confidence weights are assigned (`fixed`, `uniform_random`, `tiered`) |
| `prior_scale` | 1.0 | Global multiplier for the prior penalty |
| `prior_scale_adaptive` | False | If True, compute prior_scale from SNR automatically |
| `prior_present_penalty_scale` | 1.0 | Multiplier on present-statement confidences |
| `prior_absent_penalty_scale` | 1.0 | Multiplier on absent-statement confidences |
| `notears_lambda1` | 0.1 | L1 sparsity on W |
| `notears_lambda1_adaptive` | False | Scale lambda1 by sqrt(n_nodes / 10) |
| `notears_present_sharpness` | 2.0 | α in `exp(-α·w²)` for "present" prior penalty |
| `notears_w_threshold` | 0.3 | Post-processing: weights below this → 0 |
| `notears_present_penalty_shape` | `"exp"` | Shape function for present-prior penalties (`exp`, `1_minus_exp`, `log1p`, `l1`) |
| `notears_prior_penalty_mode` | `"additive"` | Prior penalty mode (`additive` or `multiplicative`) |
| `notears_auto_w_threshold` | False | Override w_threshold with mechanism-optimal value |
| `notears_orient_from_weights` | False | Resolve 2-cycles by keeping the direction with larger absolute weight |

---

## Soft-Prior Scoring Framework

The proposed method augments any score-based causal discovery algorithm with a
soft penalty derived from partial prior knowledge:

$$S_\text{total}(G \mid D) = S(G \mid D) + \sum_{(i,j)} \lambda_{ij} \cdot \text{penalty}_{ij}(G)$$

- $\lambda_{ij} \in (0, 1]$ is the confidence in the prior statement for edge $i \to j$.

**NOTEARS variant** — additive penalties are differentiable and integrated into the augmented Lagrangian loop:

| Shape | Formula | Behaviour |
|---|---|---|
| `exp` | $e^{-\alpha w^2}$ | Decays to 0; attraction at small weights |
| `1_minus_exp` | $1 - e^{-\alpha w^2}$ | Saturates at 1; sustained gradient |
| `log1p` | $\log(1 + w^2)$ | Logarithmic; gentle everywhere |
| `l1` | $\sqrt{w^2 + \varepsilon} \approx \|w\|$ | Constant gradient for all $\|w\| > 0$ |

Absent-prior penalty: $\text{penalty} = \lambda \cdot w^2$ (quadratic repulsion toward zero).

**Multiplicative mode** modulates the L1 coefficient per edge instead of adding a separate penalty term: present edges get L1 multiplied by $\max(0, 1 - \text{prior\_scale})$, absent edges by $1 + \text{prior\_scale}$.

**GES variant**: discrete penalty $-\text{prior\_scale} \cdot \sum \lambda_{ij} \cdot \mathbb{I}[\text{violated}]$ subtracted from BIC during greedy hill-climbing (add/remove/reverse operations).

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

# Full experiment sweeps: noise sensitivity + prior quality
python run_experiments.py

# Scaled sweeps: 10/15/20 nodes, fine noise grid, sample size, threshold
python run_scaled_experiments.py

# Directional prior sweeps (orientation vs adjacency mode)
python run_directional_prior_sweep.py
python run_directional_prior_sweep2.py

# Density and topology sweeps (ER vs scale-free vs degree-bounded)
python run_density_sweep.py

# Noise impact: 5 algorithms × 4 SNR levels × 10 seeds
python run_noise_impact_sweep.py

# Penalty shape and mode sweeps
python run_penalty_shape_sweep.py
python run_multiplicative_sweep.py

# Degree distribution sensitivity sweep (symmetric + asymmetric caps)
python run_degree_sweep.py
```

### Experiment sweeps

`run_experiments.py` runs two parameterised sweeps:

- **Noise sensitivity** — 4 data mechanisms (linear, tanh, quadratic, cubic)
  × 3 SNR levels (clean, SNR=2, SNR=1) × 3 algorithms × 5 seeds = **180 runs**
- **Prior quality** — 4 prior error rates (0.0, 0.1, 0.3, 0.5) × 3 algorithms
  × 5 seeds = **60 runs**

Results are saved to `data/noise_sweep_results.csv` and
`data/prior_quality_sweep_results.csv`.

`run_scaled_experiments.py` runs four additional sweeps:

- **Scale sweep** — 10/15/20 nodes × [linear, tanh] × 5 algorithms × 3 SNR × 10 seeds
- **Fine noise sweep** — 10 nodes, SNR [clean, 4, 2, 1, 0.5] × 5 algorithms × 2 mechanisms × 10 seeds
- **Sample sweep** — 10 nodes, samples [100, 300, 1000, 5000] × 5 algorithms × SNR=2 × 10 seeds
- **Threshold sweep** — w_threshold [0.0, 0.1, 0.2, 0.3, 0.5, 0.7] for NOTEARS / SoftPriorNOTEARS

## Test

```powershell
pytest              # 174 tests, all passing
pytest tests/ -v    # verbose
```

---

## Test Coverage

| Test file | Tests | Coverage |
|---|---|---|
| `test_linear_gaussian.py` | 1 | Generator shapes and DAG validity |
| `test_noise_injection.py` | 10 | SNR mode, measurement mode, validation errors |
| `test_nonlinear_gaussian.py` | 13 | All 3 mechanisms, reproducibility, edge cases |
| `test_prior_knowledge.py` | 23 | Coverage, error rates, confidence schemes, matrix output, orientation mode |
| `test_metrics.py` | 15 | SHD, adjacency/orientation P/R/F1 |
| `test_baselines.py` | 15 | PC, GES, NOTEARS wrappers and output validation |
| `test_soft_prior_methods.py` | 31 | SoftPriorGES, SoftPriorNOTEARS, penalty shapes, multiplicative mode |
| `test_runner.py` | 19 | Configs, single runs, sweep builders, Sachs integration, threshold sweep |
| `test_main.py` | 3 | Smoke test for entry point |
| `test_pc_experiment.py` | 1 | Legacy PC experiment |
| `test_real_data.py` | 8 | Sachs consensus DAG, data loading, runner integration |
| `test_degree_density.py` | 35 | Degree/density graph generation, caps, topology comparison |
| **Total** | **174** | **All passing** |

---

## Project Status

| Component | Status |
|---|---|
| Linear-Gaussian SEM generator | Complete |
| Noise injection (additive / measurement) | Complete |
| Nonlinear SEM generator | Complete |
| Prior knowledge generator (adjacency + orientation modes) | Complete |
| Sachs real-world dataset loader | Complete |
| Structural evaluation metrics | Complete |
| PC baseline wrapper | Complete |
| GES baseline wrapper | Complete |
| NOTEARS (from scratch) | Complete |
| Soft-Prior NOTEARS (proposed method) | Complete |
| Soft-Prior GES (proposed method) | Complete |
| Experiment runner + sweep builders | Complete |
| Alternative penalty shapes (exp, 1_minus_exp, log1p, l1) | Complete |
| Multiplicative penalty mode | Complete |
| Asymmetric present/absent penalty scaling | Complete |
| Adaptive prior_scale and lambda1 | Complete |
| Auto w_threshold by mechanism | Complete |
| 2-cycle resolution (orient_from_weights) | Complete |
| Full test suite (174 tests) | Complete |
| `run_experiments.py` sweep script | Complete |
| `run_scaled_experiments.py` (scale, noise, sample, threshold sweeps) | Complete |
| `run_directional_prior_sweep.py` / `run_directional_prior_sweep2.py` | Complete |
| `run_penalty_shape_sweep.py` / `run_multiplicative_sweep.py` | Complete |
| `run_degree_sweep.py` / `run_density_sweep.py` / `run_noise_impact_sweep.py` | Complete |
| Graph topology support (ER / scale-free / degree-bounded) | Complete |
| Degree-bounded graphs with asymmetric caps | Complete |
| `analyze_noise_impact.py` (thesis-ready LaTeX table export) | Complete |
| NOTEARS top-k edge ranking (`top_k_edges`) | Complete |
| Ensemble consensus (`src/utils/ensemble.py`) | Complete |
| GES crash fix (causal-learn NumPy 2.x compat) | Complete |
| Bootstrap stability experiment (Sachs, 100 resamples) | Complete |
| NOTEARS sign orientation experiment | Complete |
| BIC-driven top-k selection experiment | Complete |
| Experimental evaluation / results analysis | Complete |
