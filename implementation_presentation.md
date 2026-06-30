# Implementation Sequence
## Improving Causal Discovery under Noisy Data and Partial Prior Knowledge
### QMUL MSc Project 2025-26 — Trijit Reet Adhikary

---

## Slide 1: Project Foundation — Setup & Infrastructure

- Python project with `requirements.txt` (numpy, pandas, scipy, scikit-learn, networkx, causal-learn, pytest)
- Virtual environment setup, project structure organised into `src/` modules
- Entry point: `src/main.py` runs a demo parameter sweep
- Test suite scaffolded from the start

---

## Slide 2: Data Generation — Linear-Gaussian SEMs

- **`src/generators/linear_gaussian.py`**
  - Random DAG generation (Erdos–Rényi adjacency, topological ordering)
  - Linear-Gaussian structural equation model sampling
  - Noise injection: additive noise (SNR-controlled) and measurement noise
- First building block — all downstream experiments depend on controllable data

---

## Slide 3: Data Generation — Nonlinear Mechanisms

- **`src/generators/nonlinear_gaussian.py`**
  - Three nonlinear mechanisms: `tanh`, `quadratic`, `cubic`
  - Same DAG structure as linear, different functional form
- Enables testing whether soft-prior methods generalise beyond the linear case

---

## Slide 4: Prior Knowledge Generator

- **`src/generators/prior_knowledge.py`**
  - Samples edge-level prior statements from ground-truth DAG
  - Configurable: `coverage` (how many edges), `error_rate` (how many wrong)
  - Three confidence schemes: `fixed`, `uniform_random`, `tiered`
  - Two prior modes: `adjacency` (edge present/absent) and `orientation` (directional)
- This is the interface between domain knowledge and the soft-prior framework

---

## Slide 5: Evaluation Metrics

- **`src/utils/metrics.py`**
  - Structural Hamming Distance (SHD)
  - Adjacency precision / recall / F1
  - Orientation precision / recall / F1
  - Unified `compute_structural_metrics()` function
- Every experiment result flows through this module

---

## Slide 6: Baseline Algorithms — PC & GES

- **`src/models/pc.py`** — PC (Peter-Clark) wrapper using causal-learn's Fisher-Z test
- **`src/models/ges.py`** — GES (Greedy Equivalence Search) wrapper using local BIC score
- Both return standardised `AlgorithmResult` with adjacency matrix
- **Note:** GES initially crashed due to NumPy 2.x incompatibility in causal-learn — patched `LocalScoreFunction.py` (replaced `float()` with `.item()`)

---

## Slide 7: Baseline Algorithms — NOTEARS from Scratch

- **`src/models/notears.py`**
  - Full NOTEARS implementation from scratch (not a library wrapper)
  - Augmented Lagrangian optimisation with L1 regularisation
  - Post-processing: `w_threshold` to zero out small weights
  - Optional: `orient_from_weights` (2-cycle resolution), `top_k_edges`
- Gives complete control over the objective for soft-prior integration

---

## Slide 8: Proposed Method — SoftPriorNOTEARS

- **`src/models/soft_prior_notears.py`**
  - Augments the NOTEARS loss with per-edge penalty terms
  - Present-edge penalty: `exp(-α·w²)` with 3 alternative shapes (`1_minus_exp`, `log1p`, `l1`)
  - Absent-edge penalty: quadratic `w²` repulsion
  - Two penalty modes: `additive` (separate penalty term) and `multiplicative` (modulate L1 per edge)
  - Asymmetric present/absent penalty scaling
- First proposed method — differentiable prior integration

---

## Slide 9: Proposed Method — SoftPriorGES

- **`src/models/soft_prior_ges.py`**
  - Augments GES BIC score: `S_total = BIC - prior_scale · Σ λ_ij · I[violated]`
  - Discrete penalty during hill-climbing (add / remove / reverse operations)
  - Same prior interface as SoftPriorNOTEARS
- Second proposed method — complementary to NOTEARS-based approach

---

## Slide 10: Experiment Runner

- **`src/experiments/runner.py`**
  - `ExperimentConfig` dataclass — single source of truth for all parameters
  - `run_single()` — end-to-end execution: generate data → inject noise → generate priors → run algorithm → compute metrics
  - `run_sweep()` — parameterised grid sweeps returning pandas DataFrame
  - Convenience builders: `build_noise_sweep()`, `build_prior_quality_sweep()`, `build_threshold_sweep()`, `build_density_sweep()`
- This is the engine that drives all experiments

---

## Slide 11: Initial Experiments — 5-Node Noise Sensitivity

- **`run_experiments.py`** — first sweep
- 4 mechanisms × 3 SNR × 3 algorithms × 5 seeds = **180 runs**
- **Key result:** SoftPriorGES adjacency F1 = 0.85 vs PC 0.23, GES 0.27
- SoftPriorGES maintains 0.80–0.96 adjF1 across most conditions
- PC and GES collapse to near-zero at SNR=1

---

## Slide 12: Initial Experiments — Prior Quality

- Same script: 4 error rates × 3 algorithms × 5 seeds = **60 runs**
- **Key result:** SoftPriorGES adjF1 stays ~0.84 even with 50% wrong priors
- Demonstrates robustness critical for real-world applicability
- NOTEARS methods excluded due to numerical stability (later resolved)

---

## Slide 13: Scaled Experiments — 10/15/20 Nodes

- **`run_scaled_experiments.py`** — second major sweep script
- **Scale sweep:** 3 node sizes × 2 mechanisms × 3 SNR × 5 algorithms × 10 seeds = **900 runs**
- **Key finding:** SoftPriorGES leads at all sizes (adjF1 0.74→0.65→0.58)
- Performance drops as nodes increase — combinatorial search space grows

---

## Slide 14: Scaled Experiments — Fine Noise Grid

- 5 SNR (clean, 4, 2, 1, 0.5) × 2 mechanisms × 5 algorithms × 10 seeds = **500 runs**
- SoftPriorGES degrades gracefully: 0.84 (clean) → 0.37 (SNR=0.5)
- All other methods collapse at SNR ≤ 1

---

## Slide 15: Scaled Experiments — Sample Size & Threshold

- **Sample sweep:** 4 sample sizes (100–5000) × 5 algorithms × 10 seeds = **200 runs**
  - SoftPriorGES best at all sample sizes
- **Threshold sweep:** 6 thresholds × 2 algorithms × 2 mechanisms × 10 seeds = **240 runs**
  - Default w_threshold=0.3 is too aggressive
  - Optimal: 0.0 for linear, 0.1 for tanh+SoftPriorNOTEARS

---

## Slide 16: Ablation — Directional Priors

- **`run_directional_prior_sweep.py` / `run_directional_prior_sweep2.py`**
  - Orientation-mode priors encode direction, not just adjacency
  - **Finding:** Modest improvement to orientation F1
  - Limitation: `exp(-α·w²)` penalty decays for |w| > 1, limiting directional signal

---

## Slide 17: Ablation — Penalty Shapes

- **`run_penalty_shape_sweep.py`**
  - Compared `exp`, `1_minus_exp`, `log1p`, `l1` for SoftPriorNOTEARS
  - **Finding:** All alternatives produce empty graphs (oriF1 = 0.000)
  - The `exp` decay property is uniquely beneficial — strong gradient near zero, no penalty on established edges

---

## Slide 18: Ablation — Multiplicative Prior Mode

- **`run_multiplicative_sweep.py`**
  - Modulates per-edge L1 coefficient instead of adding penalty term
  - **Finding:** Works in principle but requires extreme scale values
  - Does not outperform additive baseline

---

## Slide 19: Adaptive Features — Auto-Threshold & Prior Scale

- **Auto w_threshold:** Overrides threshold by mechanism (0.0 for linear, 0.1 for tanh+SPN)
  - Takes NOTEARS from empty graphs (oriF1=0.000) to meaningful recovery (oriF1=0.324)
- **Adaptive prior_scale:** Computes prior_scale from SNR
  - SNR=1 → scale=2.0, SNR=0.5 → scale=4.0
  - Matches fixed at SNR≥2, substantially improves low-SNR performance

---

## Slide 20: Real-Data Validation — Sachs Protein Signalling

- **`src/generators/real_data.py`** — loads Sachs dataset (11 nodes, 853 samples, 17 consensus edges)
- **Key results:**
  - SoftPriorGES: adjF1 = 0.480 (best adjacency recovery)
  - NOTEARS w_thr=0.0: oriF1 = 0.268 (best orientation)
  - Performance lower than synthetic — reflects real-world non-linearities
- Pipeline now handles real data with same interface as synthetic

---

## Slide 21: Ensemble Methods

- **`src/utils/ensemble.py`**
  - Combines adjacency matrices from multiple algorithms
  - Strategies: `majority`, `intersection`, `union`
- **Best result:** SoftPriorGES + NOTEARS top-10 ensemble
  - Synthetic 10-node: adjF1 0.656
  - Sachs: adjF1 0.606 (+26% over SoftPriorGES alone)
- Bootstrap SPG (thr=0.4) + NOTEARS top-10: oriF1 2.3× better

---

## Slide 22: Top-K Edge Ranking & Weight Orientation

- **`notears_top_k_edges`**: retains *k* largest |weight| edges regardless of threshold
  - Useful when true edge count is known (e.g., Sachs has 17 edges)
- **`orient_from_weights`**: resolves 2-cycles by keeping larger |weight| direction
  - **Finding:** Does not help — 2-cycles are rare due to acyclicity constraint

---

## Slide 23: Graph Topology Support — Density & Degree Sweeps

- **`run_density_sweep.py`** — compares ER vs scale-free vs degree-bounded at matched densities
  - **Finding:** SoftPriorGES leads across all topologies
- **`run_degree_sweep.py`** — symmetric and asymmetric in/out-degree caps
  - SoftPriorGES adjF1 0.653–0.665 across all cap settings
- **`tests/test_degree_density.py`** — 35 new tests for graph generation

---

## Slide 24: Two-Stage Hybrid — Complementary Prior Roles

- **`src/models/two_stage_hybrid.py`** — splits discovery into two stages
- **Stage 1 — Skeleton (structural constraint):** GES with `prior_search_order=True`
  - Present-prior edges evaluated first in ADD phase
  - Absent-prior edges deprioritised (not skipped — penalty still decides)
- **Stage 2 — Orientation (soft preference):** Skeleton applied as hard mask to SoftPriorNOTEARS
  - Only skeleton edges receive non-zero weight
  - Same priors now act as soft directional biases for NOTEARS optimisation
- **Result:** Matches SoftPriorGES adjacency (same GES skeleton), orientation improves modestly
  - Linear: oriF1 0.427 vs 0.403 (SPG); Tanh: oriF1 0.559 vs 0.544 (SPG)
- **`run_two_stage_hybrid_sweep.py`** — 80 configs (10 seeds × 2 mechanisms × 2 algs × baseline)

---

## Slide 25: Noise Impact Analysis

- **`run_noise_impact_sweep.py`** — focused 200-run sweep: 5 algorithms × 4 SNR × 10 seeds
- **`analyze_noise_impact.py`** — exports thesis-ready LaTeX tables
- Quantifies per-algorithm degradation curves across SNR levels

---

## Slide 26: Richer Prior Types (Ancestor / Temporal_Order)

- **`run_rich_prior_sweep.py`** — 216-run sweep comparing `edge`, `ancestor`, `temporal_order` prior types
- **Results:**
  - `edge` remains best (adjF1 = 0.880)
  - `ancestor` close behind (adjF1 = 0.869)
  - `temporal_order` destroys orientation (oriF1 = 0.19 vs 0.66)
- Fixed infinite-loop bug from floating-point score ties (`_SCORE_TOLERANCE = 1e-10`)

---

## Slide 27: Latent Confounders — Positive Finding

- **`src/generators/latent_confounders.py`** — pure-root latent variables, linear-Gaussian SEM
- **`run_latent_confounder_sweep.py`** — 120 runs: 5 algorithms × 4 n_latent × 2 mechanisms × 3 seeds
- **Key result:** SoftPriorGES degrades monotonically: adjF1 0.963 → 0.782 → 0.638 → 0.589 (−30%)
- Even at n_latent=4, SoftPriorGES beats every other algorithm's unconfounded baseline
- First violated-assumption finding in the project

---

## Slide 28: Uncertainty-Aware Bootstrap Confidence

- **`src/models/bootstrap_confidence.py`** — per-edge penalty = PC frequency across 50 resamples
- **`run_uncertainty_aware_sweep.py`** — 90 runs
- **Result:** adjF1 neutral (+0.01), but oriF1 collapses 0.656 → 0.041 (−94%)
- PC detects edges everywhere in 5-node data → bootstrap confidences are uniform noise
- 7th null result overall

---

## Slide 29: Prior Search Order Correction

- Earlier +0.086 adjF1 claim at 20 nodes was noise from only 3 seeds
- **`run_prior_search_order_scale_sweep.py`** — re-ran with 10 seeds (120 runs)
- **Corrected result:** Δ adjF1 = −0.008 to +0.002 — effect is zero
- GES score function dominates search order
- Removed stale claim from thesis §4.7.7 and discussion §5.1

---

## Slide 30: Test Suite Growth

| Stage | Tests |
|---|---|
| Initial | 10 |
| After generators + metrics | 62 |
| After algorithms + runner | 139 |
| After degree/density | 174 |
| After latent confounders + rich priors | **232** |

All tests pass. Covers: generators, noise injection, priors, metrics, baselines, soft-prior methods, runner, real data, degree/density graph settings, latent confounders, prior type extensions.

---

## Slide 31: Thesis

- Written in Markdown (`thesis.md`), exported to:
  - **`thesis.docx`** — Full MSc thesis (Word, 6 chapters + appendices)
  - **`thesis_latex/thesis.tex`** — IEEE conference-paper adaptation
- Chapters: Introduction, Related Work, Methodology, Results (§4.8: 7 null results documented), Discussion, Conclusion
- All result tables and figures generated from experiment data

---

## Slide 32: Summary — Implementation Sequence

```
1.  Project setup + infrastructure
2.  Linear-Gaussian data generation
3.  Nonlinear data generation
4.  Prior knowledge generator
5.  Evaluation metrics
6.  PC + GES baseline wrappers
7.  NOTEARS from scratch
8.  SoftPriorNOTEARS (proposed)
9.  SoftPriorGES (proposed)
10. Experiment runner + sweep builders
11. Initial 5-node experiments
12. Scaled 10-15-20 node experiments
13. Ablation studies (shapes, modes, priors)
14. Adaptive features (threshold, scale)
15. Real-data validation (Sachs)
16. Ensemble methods
17. Topology (ER/SF/DB) + degree sweeps
18. Two-stage hybrid (complementary prior roles)
19. Noise impact analysis
20. Richer prior types (ancestor / temporal_order)
21. Latent confounders experiment
22. Uncertainty-aware bootstrap confidence
23. Prior search order correction
24. Thesis writing
```

---

## Slide 33: Key Takeaways

- **SoftPriorGES** is the strongest method overall — highest adjF1 across nearly all conditions
- **SoftPriorNOTEARS** can match with correct w_threshold (0.0 for linear, 0.1 for tanh)
- **Robust to noisy priors** — adjF1 ~0.84 even at 50% error rate
- **Graceful degradation under noise** — adjF1 0.84→0.37 as SNR drops from clean→0.5
- **Ensemble methods** improve over any single algorithm (+11–26% adjF1)
- **Two-stage hybrid** separates structural constraint (GES) from orientation (NOTEARS)
- **Latent confounders** degrade SoftPriorGES −30% monotonically — but it still beats all baselines
- **22 experiment sweeps** (4,417+ runs), **232 tests**, all passing
- **7 null results** reinforce the core claim: the additive penalty mechanism is what matters
