# Implementation Narrative

## Improving Causal Discovery under Noisy Data and Partial Prior Knowledge

**Trijit Reet Adhikary** — QMUL MSc Project 2025-26
Supervised by Dr Anthony Constantinou

---

## Where it started

The project began with a simple question: if you have partial, imperfect prior knowledge about a causal graph, can you use it to improve structure learning from noisy data? The literature had explored hard constraints (forcing edges in or out) but the soft-prior approach — where prior knowledge gently biases the search rather than dictating it — was relatively underexplored for score-based methods.

The first code written was the data generation layer. Without controllable data, nothing else could be tested.

## Building the foundation: data generation

**`src/generators/linear_gaussian.py`** was the first real module. It generates random DAGs using a topological ordering with Erdos–Renyi edges, then samples from a linear-Gaussian structural equation model. Noise injection came next — additive noise controlled by signal-to-noise ratio (SNR), and measurement noise. Being able to dial in exactly how noisy the data is became essential for the noise sensitivity experiments later.

Nonlinear data came shortly after in **`src/generators/nonlinear_gaussian.py`**. The same DAG structure, but with tanh, quadratic, and cubic mechanisms for the structural equations. This was important because real data is rarely linear, and the proposed methods needed to prove they worked beyond the easy case.

The prior knowledge generator (**`src/generators/prior_knowledge.py`**) turned ground-truth DAGs into partial, imperfect prior statements. It samples a configurable fraction of edges, deliberately flips some based on an error rate, and assigns confidence weights using different schemes (fixed, uniform random, tiered). Later, an `"orientation"` mode was added that generates directional prior statements rather than just adjacency.

## Measuring success

Before writing any algorithms, I built **`src/utils/metrics.py`** — Structural Hamming Distance, adjacency precision/recall/F1, orientation precision/recall/F1. Having a single `compute_structural_metrics()` function meant every experiment would be evaluated the same way, and results would be comparable across all runs.

## The baselines: PC, GES, and NOTEARS

**`src/models/pc.py`** and **`src/models/ges.py`** wrappers came next, using causal-learn's implementations. GES immediately crashed with a NumPy 2.x incompatibility — causal-learn's `LocalScoreFunction.py` tried `float()` on a matrix result. This was patched by replacing `float(...)` with `(.item())` at two call sites. It was a reminder that relying on third-party libraries comes with maintenance cost.

**`src/models/notears.py`** was implemented from scratch rather than wrapping an existing library. The augmented Lagrangian approach with L1 regularisation is well-documented, and implementing it directly gave complete control over the objective — essential for the soft-prior integration that followed. The key hyperparameter, `w_threshold`, turned out to be more consequential than expected.

## The proposed methods: SoftPriorNOTEARS and SoftPriorGES

**`src/models/soft_prior_notears.py`** extends the NOTEARS loss with per-edge penalty terms. The core idea is simple: if the prior says edge i→j exists, the loss increases when the weight is near zero via an `exp(-α·w²)` penalty. If the prior says it's absent, a quadratic `w²` penalty repels the weight toward zero. The `prior_scale` parameter controls how much weight the prior gets versus the data.

Four penalty shapes were implemented (`exp`, `1_minus_exp`, `log1p`, `l1`) and two penalty modes (`additive` and `multiplicative`). The ablation studies later showed that the exponential decay shape is uniquely effective — alternatives that saturate or have sustained gradient interfere with the acyclicity constraint and produce empty graphs.

**`src/models/soft_prior_ges.py`** took a different approach. Instead of differentiable penalties, it uses a discrete constraint-violation penalty subtracted from the BIC score during greedy hill-climbing. This turned out to be the more effective of the two proposed methods — the discrete penalty is simpler and avoids the gradient interference issues seen in the NOTEARS variant.

Late in the project, a subtle bug was discovered: the prior penalty was applied as `penalty_scale × λ` — a multiplier on BIC's per-edge coefficient `λ` — instead of an additive penalty `λ + penalty_scale`. This meant the penalty merely scaled the existing BIC edge cost rather than adding an independent prior term. At `prior_scale=1.0` the effect was negligible (multiplying by 1 changes nothing), but at higher scales the prior was far weaker than intended. Fixing this changed results primarily at high scale values (scale=5.0 on Sachs went from 0.480 to 0.857) while leaving default scale=1.0 results nearly unchanged.

## The experiment runner: making it all work together

**`src/experiments/runner.py`** ties everything together. The `ExperimentConfig` dataclass became the single source of truth for all parameters — data generation settings, noise, priors, algorithm selection, hyperparameters. `run_single()` executes one condition end-to-end, and `run_sweep()` grids over any set of parameters and returns a pandas DataFrame.

Convenience builders were added progressively: `build_noise_sweep()`, `build_prior_quality_sweep()`, `build_threshold_sweep()`, and later `build_density_sweep()`. Each builder encapsulates a specific experimental design, making the sweep scripts themselves short and declarative.

## The first experiments: 5-node proof of concept

With everything wired together, **`run_experiments.py`** ran the first real experiments: a noise sensitivity sweep (180 runs) and a prior quality sweep (60 runs), all on 5-node DAGs.

The results were encouraging enough to justify the approach. SoftPriorGES achieved adjacency F1 of 0.85 averaged across all conditions, compared to 0.23 for PC and 0.27 for GES. Even more striking was the prior quality result: SoftPriorGES maintained adjF1 around 0.84 even when half the prior statements were deliberately wrong. This robustness is critical for real-world applicability, where domain knowledge is rarely perfect.

But 5-node graphs are small. The real test would be scaling up.

## Scaling up: 10, 15, 20 nodes

**`run_scaled_experiments.py`** implemented four sweeps targeting larger graphs. The scale sweep (900 runs) tested all algorithms at 10, 15, and 20 nodes. The fine noise sweep (500 runs) tested 5 SNR levels. The sample size sweep (200 runs) tested 4 sample sizes. And the threshold sweep (240 runs) systematically evaluated w_threshold values for NOTEARS-based methods.

A critical finding emerged from the threshold sweep: the default w_threshold of 0.3 was too aggressive for most settings. At w_threshold=0.3, NOTEARS produced near-empty graphs. At 0.0, it achieved adjF1 of 0.53–0.56. SoftPriorNOTEARS on tanh data did best at 0.1 (adjF1 0.827). This led to the `auto_w_threshold` feature that selects the optimal threshold based on mechanism and algorithm.

## Ablation studies: understanding what works

Several ablation studies refined the method:

- **Directional priors** (`run_directional_prior_sweep.py`): orientation-mode priors improved orientation F1 modestly, but the `exp(-α·w²)` penalty shape limits directional signal for |w| > 1.

- **Penalty shapes** (`run_penalty_shape_sweep.py`): all alternatives to `exp` produced empty graphs. The exponential decay is uniquely beneficial.

- **Multiplicative mode** (`run_multiplicative_sweep.py`): modulating L1 per edge instead of adding a penalty term works in principle but requires extreme scale values.

- **Adaptive prior_scale**: computing prior_scale from SNR — higher noise means stronger prior — proved to be a no-regret improvement, matching fixed performance at SNR≥2 and substantially improving low-SNR results.

- **Orient from weights**, **scaled L1**, **BIC-driven top-k selection**: all tested, and all either ineffective or superseded by better approaches.

## Real data: Sachs protein signalling

The Sachs dataset (11 nodes, 853 samples, 17 consensus edges) was loaded through **`src/generators/real_data.py`** and benchmarked across all 5 algorithms. Performance was substantially lower than on synthetic data at similar scale — SoftPriorGES achieved adjF1 of 0.462 versus 0.74 on 10-node synthetic — reflecting real-world non-linearities and measurement noise. But the pipeline generalised to real data without modification, which was an important validation step.

## Ensemble methods: combining strengths

**`src/utils/ensemble.py`** was a late addition that ended up producing the best results. By combining SoftPriorGES (good adjacency recovery) with NOTEARS top-10 (good orientation), the ensemble achieved adjF1 of 0.588 on Sachs — a 27% improvement over SoftPriorGES alone. On synthetic data, the same ensemble achieved adjF1 of 0.656.

## Topology sweeps: beyond Erdos–Renyi

The final major addition was support for multiple graph topologies. The generator was extended with `_scale_free_adjacency()` and `_degree_bounded_adjacency()` functions, and the experiment config gained `graph_type`, `max_in_degree`, and `max_out_degree` fields.

**`run_density_sweep.py`** compared ER, scale-free, and degree-bounded graphs at matched densities. **`run_degree_sweep.py`** tested symmetric and asymmetric degree caps (8 settings × 5 algorithms × 10 seeds). The finding across both sweeps was consistent: SoftPriorGES leads regardless of topology.

This work also added 35 new tests in **`tests/test_degree_density.py`** — the largest single test file in the project, covering graph generation, degree caps, topology comparison, and experiment runner integration.

## Two-stage hybrid: complementary prior roles

**`src/models/two_stage_hybrid.py`** splits the discovery process into two stages where prior knowledge plays a fundamentally different role in each:

- **Stage 1 — Skeleton (structural constraint):** GES with `prior_search_order=True` evaluates present-prior edges first in the ADD phase and deprioritises absent-prior edges. The penalty mechanism guides the search toward a skeleton that respects the prior's adjacency claims.
- **Stage 2 — Orientation (soft preference):** The skeleton from Stage 1 is applied as a hard mask to SoftPriorNOTEARS. Only skeleton edges receive non-zero weight, but the same priors now act as soft directional preferences during NOTEARS's continuous optimisation.

**`run_two_stage_hybrid_sweep.py`** compared the hybrid against SoftPriorGES and SoftPriorNOTEARS on 10-node graphs (80 configs: 10 seeds × 2 mechanisms × 2 prior-informed algs + baseline). Results:
- Matches SoftPriorGES adjacency (0.667 linear, 0.831 tanh) — the skeleton is the same GES output.
- Orientation improves modestly on both mechanisms: linear oriF1 0.427 (vs 0.403 for SPG), tanh oriF1 0.559 (vs 0.544 for SPG).

The hybrid concept is the most principled in the ablation suite: it uses priors as structural constraints during skeleton discovery and as soft preferences during orientation — a clean separation of concerns.

A subsequent sweep tested **prior-informed weight initialisation** (`w_init_scale`) for NOTEARS — initialising present-prior edges with non-zero values proportional to their confidence. This produced flat results on linear data and degraded tanh performance (any non-zero init biased toward the 10% incorrect priors). The feature was reverted and the negative result documented in `experiment_results/w_init_sweep.md`.

## A final pass: noise impact analysis

**`run_noise_impact_sweep.py`** ran a focused 200-run sweep quantifying per-algorithm degradation curves across SNR levels. **`analyze_noise_impact.py`** exports the results as LaTeX tables ready for the thesis.

## The test suite

The test suite grew alongside the codebase:

- **Phase 1** — generators and metrics: 62 tests
- **Phase 2** — algorithms and runner: 139 tests
- **Phase 3** — degree/density: 174 tests

Every test passes. The suite covers generators, noise injection, priors, metrics, all 5 algorithms, the experiment runner, real-data loading, and graph topology settings.

## The thesis

The final deliverable was the thesis itself — written in Markdown (`thesis.md`), then exported to Word (`thesis.docx`) for submission and LaTeX (`thesis_latex/thesis.tex`) for potential IEEE publication. It covers the full arc from introduction and related work through methodology, results (all 6 experiment sweeps + 9 ablation studies including the two-stage hybrid and prior-guided search order), discussion, and conclusion.

## What the sequence tells us

Looking back at the implementation order, a few patterns stand out:

1. **Data first, algorithms second.** The generators were built and tested before any algorithm code was written. This meant algorithms could be debugged against known ground truth from day one.

2. **Baselines before proposed methods.** PC, GES, and NOTEARS were implemented first, so the soft-prior methods could be compared against them immediately.

3. **Simple experiments before complex ones.** The 5-node proof of concept came before the 10-20 node scaled sweeps. Results at small scale guided decisions about which directions to pursue at larger scale.

4. **Synthetic before real.** The Sachs dataset was only introduced after the method was well-understood on synthetic data, avoiding the confounding factors that real data introduces.

5. **The most valuable results came from the simplest ideas.** The ensemble method (just taking majority votes across algorithm outputs) was one of the last additions and produced some of the best results. The auto-threshold feature was a simple lookup table. The adaptive prior_scale was a single formula. Sometimes the biggest gains are in the configuration, not the algorithm.
6. **The two-stage hybrid is the most conceptually clean design.** Separating skeleton discovery (where priors act as structural constraints) from orientation (where priors act as soft preferences) proved elegant and effective — matching the best adjacency recovery while improving orientation. It also confirmed that the two roles of prior knowledge are complementary and can be addressed by different algorithms.
