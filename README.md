# QMUL MSc Project 2025–26

**Improving Causal Discovery under Noisy Data and Partial Prior Knowledge**
Queen Mary University of London — supervised by Dr Anthony Constantinou

**Student:** Trijit Reet Adhikary

---

## Overview

This project investigates how causal discovery algorithms can be improved when
the observed data is noisy and partial prior knowledge about the causal structure
is available. The pipeline covers synthetic data generation, noise injection,
baseline algorithm wrappers, a novel soft-prior scoring framework, and a
parameterised experiment runner with structural evaluation metrics.

**Proposed methods:** SoftPriorNOTEARS and SoftPriorGES augment score-based causal
discovery with confidence-weighted differentiable penalty terms derived from
partial prior knowledge. A TwoStageHybrid pipeline (constraint-based skeleton
via GES search order, then soft orientation via NOTEARS) is also implemented.

**Advanced features:** Latent confounder simulation, rich prior types (edge /
ancestor / temporal order), Bayesian confidence updating, active learning of
prior statements, bootstrap-based uncertainty estimation, and 22 parameter
sweeps totalling 4,417+ experiment runs across 5 algorithms, 4 data mechanisms,
graph sizes up to 20 nodes, and sample sizes from 100–5,000.

---

## Repository Structure

```
analyze_csvs.py                  # Utility: analyse experiment CSV results
analyze_noise_impact.py          # Noise impact analysis + thesis-ready LaTeX table
generate_figures.py              # Generate publication figures from sweep results
verify_claims.py                 # Verify thesis claims against raw CSV data
run_experiments.py               # Core sweeps: noise sensitivity + prior quality
run_scaled_experiments.py        # Scale, fine-noise, sample-size, threshold sweeps
run_density_sweep.py             # Density / topology sweeps (ER, scale-free, degree-bounded)
run_directional_prior_sweep.py   # Orientation vs adjacency prior modes
run_directional_prior_sweep2.py  # Higher prior_scale follow-up
run_multiplicative_sweep.py      # Additive vs multiplicative prior penalty modes
run_noise_impact_sweep.py        # 5 algorithms × 4 SNR × 10 seeds
run_penalty_shape_sweep.py       # Alternative penalty shapes for SoftPriorNOTEARS
run_degree_sweep.py              # In-degree / out-degree caps for degree-bounded graphs
run_bayesian_update_sweep.py     # Bayesian confidence updating (NOTEARS)
run_bayesian_update_ges_sweep.py # Bayesian confidence updating (GES)
run_active_learning_sweep.py     # Active learning vs random edge selection
run_rich_prior_sweep.py          # Edge vs ancestor vs temporal-order priors
run_latent_confounder_sweep.py   # Latent confounder experiments
run_uncertainty_aware_sweep.py   # Bootstrap confidence weighting
run_two_stage_hybrid_sweep.py    # Two-stage hybrid evaluation
run_sachs_sweep.py               # Real-world Sachs dataset evaluation
run_prior_search_order_sweep.py          # Prior search order effects
run_prior_search_order_scale_sweep.py    # Higher-powered search order replication
run_per_edge_sweep.py            # Per-edge penalty scaling
run_confidence_form_sweep.py     # Confidence penalty forms for GES
src/
  main.py                        # Entry point — runs a demo parameter sweep
  generators/
    linear_gaussian.py           # Linear-Gaussian DAG SEM generator + noise injection
    nonlinear_gaussian.py        # Nonlinear SEM generator (tanh / quadratic / cubic)
    prior_knowledge.py           # Prior statement generation + Bayesian updating
    real_data.py                 # Real-world dataset loader (Sachs protein-signalling)
    latent_confounders.py        # Latent confounder data generator
  models/
    result.py                    # Shared AlgorithmResult output type + causal-learn converter
    pc.py                        # PC algorithm wrapper (causal-learn)
    ges.py                       # GES wrapper (causal-learn, with NumPy 2.x compat fix)
    notears.py                   # NOTEARS linear implementation from scratch
    soft_prior_notears.py        # Soft-prior-augmented NOTEARS (proposed method)
    soft_prior_ges.py            # Soft-prior greedy score search (proposed method)
    two_stage_hybrid.py          # Two-stage hybrid (GES skeleton + NOTEARS orientation)
    bootstrap_confidence.py      # Bootstrap-based per-edge confidence estimation
    active_learning.py           # Uncertainty-driven active learning of prior statements
    pc_experiment.py             # Legacy standalone PC experiment
  utils/
    metrics.py                   # Structural evaluation metrics (SHD, P/R/F1)
    ensemble.py                  # Ensemble consensus (majority / intersection / union)
  experiments/
    runner.py                    # Experiment runner + parameter sweep builders
data/                            # Generated sweep results (35 CSV files)
  real_datasets/sachs.csv        # Sachs protein-signalling data (11 vars, 853 obs)
  csv_deep_analysis.md           # Per-condition breakdowns for all sweeps
tests/                           # pytest test suite (232 tests, all passing)
figures/                         # Generated publication figures (10 PNGs)
thesis_latex/                    # Final report LaTeX source: thesis.tex, figures/, IEEEtran.cls
                                 #   (compiled PDF submitted separately; rebuild with
                                 #    pdflatex thesis.tex — run twice to resolve references)
```

---

## Implemented Components

### Data Generation

| Module | Description |
|---|---|
| `generators/linear_gaussian.py` | Generates random DAGs (ER / scale-free / degree-bounded) and samples from linear-Gaussian SEMs; supports additive and measurement noise injection (SNR-controlled or fixed scale) |
| `generators/nonlinear_gaussian.py` | Same DAG structure but with nonlinear mechanisms: `tanh`, sign-preserving `quadratic`, and `cubic` |
| `generators/prior_knowledge.py` | Samples prior statements from the ground-truth DAG with configurable coverage, error rate, and confidence scheme (`fixed`, `uniform_random`, `tiered`). Supports three prior types (`edge`, `ancestor`, `temporal_order`), two prior modes (`adjacency`, `orientation`), and Bayesian confidence updating with beta-binomial conjugate updates |
| `generators/real_data.py` | Loads the Sachs protein-signalling network (Sachs et al., Science 2005) with consensus ground-truth DAG (11 nodes, 17 edges, 853 samples) |
| `generators/latent_confounders.py` | Generates data with hidden confounders affecting subsets of observed variables |

### Algorithms

| Module | Algorithm | Notes |
|---|---|---|
| `models/pc.py` | PC (Peter-Clark) | Wraps causal-learn; Fisher-Z independence test |
| `models/ges.py` | GES (Greedy Equivalence Search) | Wraps causal-learn; local BIC score; includes NumPy 2.x monkey-patch |
| `models/notears.py` | NOTEARS linear | Implemented from scratch; augmented Lagrangian with L1 regularisation. 2-cycle resolution via `orient_from_weights`; top-k edge ranking |
| `models/soft_prior_notears.py` | **SoftPriorNOTEARS** (proposed) | Adds per-edge differentiable penalty terms to the NOTEARS objective. 4 penalty shapes (`exp`, `1_minus_exp`, `log1p`, `l1`), two penalty modes (`additive`, `multiplicative`), asymmetric present/absent weighting, and Bayesian confidence updating |
| `models/soft_prior_ges.py` | **SoftPriorGES** (proposed) | Greedy DAG search with discrete prior penalty subtracted from BIC. Supports asymmetric present/absent scaling, prior search ordering (prioritising present-prior edges in ADD phase), rich prior violation checks via transitive closure, and 3 confidence penalty forms (`linear`, `squared`, `neg_log`) |
| `models/two_stage_hybrid.py` | **TwoStageHybrid** | Stage 1: GES constrained by prior search order to build skeleton; Stage 2: SoftPriorNOTEARS with skeleton mask for soft orientation |
| `models/bootstrap_confidence.py` | Bootstrap confidence | Estimates per-edge confidence via PC on bootstrap-resampled data; used as penalty weights in soft-prior methods |
| `models/active_learning.py` | Active learning | Uncertainty-driven edge selection using bootstrap; queries an expert oracle (ground-truth DAG) to label edges with highest uncertainty |

### Evaluation

| Module | Description |
|---|---|
| `utils/metrics.py` | `structural_hamming_distance`, adjacency precision/recall/F1, orientation precision/recall/F1; all unified in `compute_structural_metrics()` |
| `utils/ensemble.py` | Ensemble consensus methods (majority voting, intersection, union) combining multiple algorithm outputs |

### Experiment Runner

| Module | Description |
|---|---|
| `experiments/runner.py` | `ExperimentConfig` + `RunResult` dataclasses; `run_single()` for end-to-end single runs with error capture; `run_sweep()` returning a `pd.DataFrame`; sweep builders for noise, prior quality, threshold, density, and more |

The `ExperimentConfig` exposes many tunable parameters (43 fields):

| Field | Default | Description |
|---|---|---|
| `n_samples` | 500 | Number of observations |
| `n_nodes` | 5 | Number of variables |
| `edge_prob` | 0.3 | Edge probability for DAG generation |
| `graph_type` | `"erdos_renyi"` | DAG topology: `"erdos_renyi"`, `"scale_free"`, or `"degree_bounded"` |
| `max_in_degree` | `None` | Max in-degree (degree_bounded only) |
| `max_out_degree` | `None` | Max out-degree (degree_bounded only) |
| `mechanism` | `"linear"` | Data mechanism: `"linear"`, `"tanh"`, `"quadratic"`, `"cubic"`, `"sachs"` |
| `snr` | `None` | Signal-to-noise ratio (None = clean) |
| `n_latent` | 0 | Number of latent confounders |
| `latent_edge_prob` | 0.4 | Latent-to-observed edge probability |
| `algorithm` | `"PC"` | Algorithm to run |
| `prior_mode` | `"adjacency"` | Prior mode: `"adjacency"` or `"orientation"` |
| `prior_type` | `"edge"` | Prior type: `"edge"`, `"ancestor"`, or `"temporal_order"` |
| `prior_coverage` | 1.0 | Fraction of pairs with a prior statement |
| `prior_error_rate` | 0.0 | Fraction of deliberately incorrect priors |
| `prior_confidence_scheme` | `"fixed"` | Confidence assignment: `"fixed"`, `"uniform_random"`, or `"tiered"` |
| `prior_scale` | 1.0 | Global multiplier for prior penalty |
| `prior_scale_adaptive` | `True` | Auto-compute prior_scale from SNR |
| `prior_present_penalty_scale` | 1.0 | Multiplier on present-statement confidences |
| `prior_absent_penalty_scale` | 1.0 | Multiplier on absent-statement confidences |
| `prior_search_order` | `False` | Prioritize present-prior edges in GES ADD phase |
| `notears_lambda1` | 0.1 | L1 sparsity on W |
| `notears_lambda1_adaptive` | `False` | Scale lambda1 by sqrt(n_nodes / 10) |
| `notears_w_threshold` | 0.3 | Post-processing: weights below this → 0 |
| `notears_auto_w_threshold` | `True` | Override w_threshold with mechanism-optimal value |
| `notears_present_sharpness` | 2.0 | α in `exp(-α·w²)` for "present" prior penalty |
| `notears_present_penalty_shape` | `"exp"` | Shape function (`exp`, `1_minus_exp`, `log1p`, `l1`) |
| `notears_prior_penalty_mode` | `"additive"` | Penalty mode (`additive` or `multiplicative`) |
| `notears_orient_from_weights` | `False` | Resolve 2-cycles by keeping direction with larger absolute weight |
| `notears_top_k_edges` | `None` | Keep only top-k edges by weight |
| `use_bootstrap_confidence` | `False` | Use bootstrap frequencies as penalty weights |
| `bootstrap_n_resamples` | 50 | Number of bootstrap resamples |
| `bayesian_update_eta` | 0.0 | Learning rate for Bayesian confidence updating |
| `confidence_penalty_form` | `"linear"` | GES confidence mapping (`linear`, `squared`, `neg_log`) |
| `dag_seed` | 7 | Seed for DAG / data generation |
| `prior_seed` | 0 | Seed for prior generation |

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

**TwoStageHybrid**: Stage 1 uses GES with prior-driven search ordering to build a structural skeleton; Stage 2 runs SoftPriorNOTEARS with a skeleton mask that restricts which edges can be discovered, combining constraint-based and score-based approaches.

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
> incompatibility — `local_score_BIC_from_cov` calls `float()` on a 1×1 matrix
> result, which newer NumPy refuses to convert. **No manual fix is required:**
> `src/models/ges.py` applies a monkey-patch at import time that replaces the
> function reference resolved by `ges()`. The installed package is left
> untouched, so the repository runs as-is on a clean `pip install -r requirements.txt`.

---

## Run

> **Windows note:** use `python`, not `python3`. The virtual environment provides
> `python.exe` only, so `python3` falls through to the system/Store install, which
> does not have `causal-learn` and will raise `ModuleNotFoundError: No module named
> 'causallearn'`.

```powershell
# Demo sweep: 2 noise levels × 5 algorithms × 2 seeds (20 runs)
python -m src.main

# Demo sweep with data export
python -m src.main --save-data --output-dir data/generated

# Core sweeps: noise sensitivity + prior quality
python run_experiments.py

# Scale, fine-noise, sample-size, and threshold sweeps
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

# Degree distribution sensitivity
python run_degree_sweep.py

# Bayesian confidence updating (NOTEARS and GES)
python run_bayesian_update_sweep.py
python run_bayesian_update_ges_sweep.py

# Active learning vs random edge selection
python run_active_learning_sweep.py

# Rich prior types (edge, ancestor, temporal_order)
python run_rich_prior_sweep.py

# Latent confounder experiments
python run_latent_confounder_sweep.py

# Bootstrap confidence weighting
python run_uncertainty_aware_sweep.py

# Two-stage hybrid evaluation
python run_two_stage_hybrid_sweep.py

# Real-world Sachs dataset evaluation
python run_sachs_sweep.py

# Prior search order effects
python run_prior_search_order_sweep.py
python run_prior_search_order_scale_sweep.py

# Per-edge penalty scaling
python run_per_edge_sweep.py

# Confidence penalty forms for GES
python run_confidence_form_sweep.py
```

### Core experiment sweeps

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

---

## Test

```powershell
pytest              # 232 tests, all passing
pytest tests/ -v    # verbose
```

### Test Coverage

| Test file | Tests | Coverage |
|---|---|---|
| `test_linear_gaussian.py` | 1 | Generator shapes and DAG validity |
| `test_noise_injection.py` | 10 | SNR mode, measurement mode, validation errors |
| `test_nonlinear_gaussian.py` | 13 | All 3 mechanisms, reproducibility, edge cases |
| `test_prior_knowledge.py` | 31 | Coverage, error rates, confidence schemes, matrix output, orientation mode, rich priors, Bayesian updating |
| `test_metrics.py` | 15 | SHD, adjacency/orientation P/R/F1 |
| `test_baselines.py` | 15 | PC, GES, NOTEARS wrappers and output validation |
| `test_soft_prior_methods.py` | 37 | SoftPriorGES, SoftPriorNOTEARS, penalty shapes, multiplicative mode |
| `test_runner.py` | 19 | Configs, single runs, sweep builders, Sachs integration, threshold sweep |
| `test_main.py` | 3 | Smoke test for entry point |
| `test_pc_experiment.py` | 1 | Legacy PC experiment |
| `test_real_data.py` | 8 | Sachs consensus DAG, data loading, runner integration |
| `test_degree_density.py` | 35 | Degree/density graph generation, caps, topology comparison |
| `test_latent_confounders.py` | 7 | Latent confounder generation |
| `test_rich_priors.py` | 29 | Ancestor and temporal-order prior types |
| `test_active_learning.py` | 8 | Active learning edge selection |
| **Total** | **232** | **All passing** |

---

## Project Status

| Component | Status |
|---|---|
| Linear-Gaussian SEM generator | Complete |
| Noise injection (additive / measurement) | Complete |
| Nonlinear SEM generator | Complete |
| Prior knowledge generator (edge / ancestor / temporal_order) | Complete |
| Sachs real-world dataset loader | Complete |
| Latent confounder generator | Complete |
| Structural evaluation metrics | Complete |
| Ensemble consensus | Complete |
| PC baseline wrapper | Complete |
| GES baseline wrapper | Complete |
| NOTEARS (from scratch) | Complete |
| **SoftPriorNOTEARS** (proposed) | Complete |
| **SoftPriorGES** (proposed) | Complete |
| **TwoStageHybrid** (proposed) | Complete |
| Bootstrap confidence estimation | Complete |
| Active learning of prior statements | Complete |
| Experiment runner + sweep builders | Complete |
| Alternative penalty shapes (exp, 1_minus_exp, log1p, l1) | Complete |
| Multiplicative penalty mode | Complete |
| Asymmetric present/absent penalty scaling | Complete |
| Adaptive prior_scale and lambda1 | Complete |
| Auto w_threshold by mechanism | Complete |
| 2-cycle resolution (orient_from_weights) | Complete |
| Top-k edge ranking (top_k_edges) | Complete |
| Rich prior types (ancestor, temporal_order) | Complete |
| Bayesian confidence updating (NOTEARS + GES) | Complete |
| Active learning vs random baseline | Complete |
| Prior search ordering for GES | Complete |
| Confidence penalty forms (linear, squared, neg_log) | Complete |
| Per-edge penalty scaling | Complete |
| Latent confounder experiments | Complete |
| Graph topology support (ER / scale-free / degree-bounded) | Complete |
| Degree-bounded graphs with asymmetric caps | Complete |
| Full test suite (232 tests) | Complete |
| `run_experiments.py` sweep script | Complete |
| `run_scaled_experiments.py` sweep script | Complete |
| `run_directional_prior_sweep.py` / `run_directional_prior_sweep2.py` | Complete |
| `run_penalty_shape_sweep.py` / `run_multiplicative_sweep.py` | Complete |
| `run_degree_sweep.py` / `run_density_sweep.py` / `run_noise_impact_sweep.py` | Complete |
| `run_bayesian_update_sweep.py` / `run_bayesian_update_ges_sweep.py` | Complete |
| `run_active_learning_sweep.py` / `run_rich_prior_sweep.py` | Complete |
| `run_latent_confounder_sweep.py` / `run_uncertainty_aware_sweep.py` | Complete |
| `run_two_stage_hybrid_sweep.py` / `run_sachs_sweep.py` | Complete |
| `run_prior_search_order_sweep.py` / `run_per_edge_sweep.py` | Complete |
| `run_confidence_form_sweep.py` | Complete |
| `analyze_noise_impact.py` (thesis-ready LaTeX table export) | Complete |
| `analyze_csvs.py` (result analysis) | Complete |
| `generate_figures.py` (publication figures) | Complete |
| `verify_claims.py` (thesis claim verification) | Complete |
| Experimental evaluation / results analysis | Complete |
