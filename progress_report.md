**Progress Report**

Improving Causal Discovery under Noisy Data and Partial Prior Knowledge

**Student:** Trijit Reet Adhikary **Supervisor:** Dr Anthony
Constantinou

**What I\'ve Done So Far**

**Literature Review & Problem Scoping**

This part is done and submitted as the Project Definition document. The
scope is pretty well locked in at this point: I\'m focusing on
continuous tabular data from structural equation models (SEMs), DAGs
without any latent confounders, and a soft-prior scoring framework that
extends the standard BIC score with weighted penalty terms. No scope
creep, which is good.

**Implementation (\~4,000 lines of Python)**

Here's a breakdown of what's actually been built:

**Data Generation**

- Linear-Gaussian SEMs with configurable additive and measurement noise
  (SNR-controlled). You can dial the signal-to-noise ratio to simulate
  different levels of data corruption.

- Nonlinear variants too --- tanh, quadratic, and cubic mechanisms ---
  so the experiments aren't limited to the easy linear case.

- A prior knowledge generator that samples edge-level statements from
  the ground truth DAG, with controllable coverage (how many edges you
  know about), error rate (how many of those are wrong), and three
  confidence schemes: fixed, uniform random, and tiered. Supports both
  adjacency-mode and orientation-mode (directional) priors.

**Algorithms**

- **PC and GES** --- the standard baselines, wrapped from causal-learn.
  PC uses the Fisher-Z independence test; GES uses a local BIC score.

- **NOTEARS linear** --- implemented from scratch using the augmented
  Lagrangian approach with L1 regularisation. This was more involved
  than using a library, but it gives full control over the objective for
  what comes next.

- **SoftPriorGES and SoftPriorNOTEARS** --- the proposed methods. Both
  augment their respective scoring functions with a penalty term:

> *S_total(G \| D) = BIC(G \| D) − prior_scale · Σ λ_ij ·
> violation_penalty(G)*

Here, λ_ij is the confidence in each prior statement. For edges believed
to be present, there's a smooth attraction penalty toward non-zero
weight; for edges believed to be absent, there's a quadratic repulsion
toward zero. The GES variant uses a discrete indicator of constraint
violation instead.

SoftPriorNOTEARS supports additional configurable features:
- **Penalty shapes** (`present_penalty_shape`): four alternatives
  (`exp`, `1_minus_exp`, `log1p`, `l1`) for the present-edge penalty.
- **Penalty mode** (`prior_penalty_mode`): additive (default) or
  multiplicative (modulates per-edge L1 coefficient instead of adding
  a separate penalty term).
- **Adaptive prior scale** (`prior_scale_adaptive`): automatically
  computes `prior_scale` from SNR — higher noise → stronger prior.
- **Adaptive L1** (`notears_lambda1_adaptive`): scales lambda1 by
  `sqrt(n_nodes / 10)` for larger graphs.

**Evaluation & Experiment Runner**

- Structural Hamming Distance (SHD), adjacency precision/recall/F1, and
  orientation precision/recall/F1 are all computed via a unified metrics
  module.

- A parameterised experiment runner handles noise sensitivity, prior
  quality, scale, sample-size, threshold, penalty-shape, multiplicative,
  threshold-orient, adaptive-scale, and L1-scale sweeps, returning
  results as a pandas DataFrame.

- **174 tests, all passing** (excluding 8 pre-existing GES failures in
  the upstream causallearn library) — covers generators, algorithms,
  metrics, sweep builders, real-data loader, entry point, and
  degree/density graph settings.

**Scaled Experiments (10--20 nodes)**

Four scaled sweeps have been implemented and run:

- **Scale sweep** --- 10, 15, and 20 nodes × linear/tanh × all 5
  algorithms (PC, GES, NOTEARS, SoftPriorGES, SoftPriorNOTEARS) × 3 SNR
  levels × 10 seeds.

- **Fine noise sweep** --- 10 nodes × 5 SNR levels (clean, 4, 2, 1, 0.5)
  × all 5 algorithms × linear/tanh × 10 seeds.

- **Sample size sweep** --- 10 nodes × 4 sample sizes (100, 300, 1000,
  5000) × all 5 algorithms × SNR=2 × linear × 10 seeds.

- **Noise impact sweep** --- 10 nodes, 5 algorithms × 4 SNR levels (clean, 2, 1, 0.5) × 10 seeds = 200 runs, with `analyze_noise_impact.py` exporting thesis-ready LaTeX tables.

- **Degree distribution sweep** --- 10 nodes, degree-bounded topology with
  symmetric caps (2,2), (3,3), (4,4), (5,5) × all 5 algorithms × 10 seeds
  (200 runs), plus ER and scale-free baselines (100 runs) — all at
  edge_prob=0.4, SNR=2. Confirms SoftPriorGES is robust across degree
  constraints (adjF1 0.653–0.665 across all caps).

Results are saved as CSV in `data/`.

**Initial Experimental Results (5-node DAGs)**

I ran two sweeps on 5-node DAGs (300 samples, 5 seeds per condition): a
noise sensitivity sweep (180 runs) and a prior quality sweep (60 runs),
240 runs in total. Here\'s what came out:

**Noise Sensitivity Sweep**

The noise sweep covers 4 data mechanisms (linear, tanh, quadratic,
cubic) × 3 SNR levels (clean, SNR=2, SNR=1) × 3 algorithms × 5 seeds =
180 runs. Summary of average performance across all conditions:

  ----------------------- ----------------------- -----------------------
  **Algorithm**           **Avg Adj F1**          **Avg Ori F1**

  PC                      0.23                    0.20

  GES                     0.27                    0.21

  SoftPriorGES            0.85                    0.33
  ----------------------- ----------------------- -----------------------

The headline number is SoftPriorGES maintaining adjacency F1 typically
between 0.80 and 0.96 across most conditions, with occasional lower
values (~0.50--0.67) on the quadratic and cubic mechanisms with certain
seeds. PC and GES both
degrade sharply as noise increases --- at SNR=1 they often collapse to
near-zero. SoftPriorGES holds up because the prior anchors the search
even when the data signal is weak.

Orientation F1 is more uniform across algorithms, which makes sense: the
prior I'm using only provides adjacency information (edge
present/absent), not direction. So there's no directional signal being
injected, and all methods are roughly equally uncertain about
orientation.

**Prior Quality Sweep**

This sweep tests robustness to prior errors: 4 error rates (0%, 10%,
30%, 50%) × 3 algorithms × 5 seeds = 60 runs, all at SNR=2. The key
finding is that SoftPriorGES is surprisingly robust --- adjacency F1
stays around 0.84 even when half the prior statements are wrong. That's
a good sign for real-world applicability, where domain knowledge is
rarely perfect.

PC and GES are unaffected by prior quality because they don't use priors
at all --- they hover around 0.35--0.38 regardless. The NOTEARS-based
methods were excluded from this sweep due to a now-resolved numerical
stability issue (see below).

**NOTEARS w_threshold Optimisation**

The NOTEARS w_threshold parameter (post-processing threshold that zeros
out small edge weights) was configurable in the sweep builder but was
not being passed through to the `run_notears` call --- it always used
the default of 0.3. This has been fixed, and a dedicated threshold sweep
was run:

- 6 threshold values (0.0, 0.1, 0.2, 0.3, 0.5, 0.7) × 2 algorithms
  (NOTEARS, SoftPriorNOTEARS) × 2 mechanisms (linear, tanh) × 10 seeds =
  240 runs, all successful.

**Key finding:** The default threshold of 0.3 is too aggressive for most
settings. The optimal values are:

  ------------------------------------------------ ------- --------- -------
  **Algorithm**           **Mechanism**             **Best** **Adj F1** **Ori
                                                     thr**            F1**
  NOTEARS                linear                    0.0     0.533     0.311
  NOTEARS                tanh                      0.0     0.564     0.333
  SoftPriorNOTEARS       linear                    0.0     0.535     0.308
  SoftPriorNOTEARS       tanh                      0.1     0.827     0.721
  ------------------------------------------------ ------- --------- -------

Using w_threshold=0.0 gives the best results for linear mechanisms,
while SoftPriorNOTEARS on tanh benefits from a small positive threshold
(0.1).

**Orientation Priors (Directional Prior Knowledge)**

The initial experiments used adjacency-only priors (edge present/absent
with no direction), which limits orientation recovery. An orientation
mode was added to the prior generator: for each true edge i→j, it
generates a pair of statements — `(i,j, present)` and `(j,i, absent)`
— directly encoding directional signal. A dedicated sweep (300 samples,
10 nodes, 10 seeds) confirmed that directional priors improve orientation
F1 modestly, but the effect is constrained by the `exp(−α·w²)` penalty
shape decaying to near-zero gradient for |w| > 1.

**Alternative NOTEARS Penalty Shapes**

Four penalty shapes were implemented and compared for SoftPriorNOTEARS:

  - `exp(−α·w²)` (baseline, sharpness α=2.0)
  - `1 − exp(−α·w²)` (saturating penalty, same α)
  - `log(1 + |w|)` (`log1p`, logarithmic growth)
  - `|w|` (`l1`, linear growth)

A 36-run sweep (4 shapes × 3 prior_scale values × 3 seeds) showed that
**all alternatives universally produce empty graphs (oriF1 = 0.000)**.
The `exp` decay property is beneficial — it provides strong gradient
near zero (where edges transition from present↔absent) but doesn't
penalise already-established large weights. The alternatives either
saturate too early or provide sustained gradient that interferes with
the data loss + acyclicity constraint.

**Multiplicative Prior Mode**

Instead of adding a separate penalty term, multiplicative mode modulates
the per-edge L1 coefficient: present edges get `λ × max(0, 1−scale)`
(reduced sparsity pressure), absent edges get `λ × (1+scale)`
(increased sparsity pressure). A 24-run sweep (7 prior_scale values ×
3 seeds) showed:

| Mode | prior_scale | Mean oriF1 |
|------|:-----------:|:----------:|
| additive (baseline) | 1.0 | **0.500** |
| multiplicative | 0.25 | 0.000 |
| multiplicative | 1.0 | 0.000 |
| multiplicative | 5.0 | 0.356 |

Multiplicative mode works in principle (non-zero oriF1 at high scale)
but does not outperform the additive baseline. The mechanism is sound
but requires extreme scale values to overcome data + acyclicity terms.

**Mechanism-specific w_threshold (Auto-threshold)**

Based on the threshold sweep, `notears_auto_w_threshold` was
implemented: when enabled, it overrides `notears_w_threshold` with the
optimal value per mechanism — 0.0 for linear, 0.1 for
tanh+SoftPriorNOTEARS, 0.3 otherwise. A 24-run comparison sweep showed:

| Config | NOTEARS oriF1 | SoftPriorNOTEARS oriF1 |
|--------|:------------:|:----------------------:|
| w_thr=0.3 (default) | 0.000 | **0.500** |
| w_thr=0.0 | **0.324** | 0.345 |
| auto-threshold | **0.324** | 0.345 |

The auto-threshold is a clear win for bare NOTEARS (empty graphs →
meaningful recovery) and should be used as the default in main
experiment tables.

**Orientation from Weights (Post-processing)**

A `notears_orient_from_weights` flag was added: when both W[i,j] and
W[j,i] survive thresholding, it resolves the 2-cycle by keeping the
direction with larger absolute weight. Testing showed this feature
**does not help** — 2-cycles are rare due to the acyclicity constraint,
and with w_threshold=0.0 the dense weight matrix causes random
orientation choices. Not recommended for thesis tables.

**Adaptive prior_scale by SNR**

A `prior_scale_adaptive` flag automatically computes prior_scale from
the signal-to-noise ratio:

  - `snr=None` (no noise) → scale=1.0
  - `snr=1.0` → scale=2.0
  - `snr=0.5` → scale=4.0

A 30-run sweep across 5 SNR levels confirmed:

| SNR | Fixed oriF1 | Adaptive oriF1 | Improvement |
|:---:|:-----------:|:--------------:|:-----------:|
| 0.5 | 0.000 | 0.222 | +0.222 |
| 1.0 | 0.000 | **0.619** | **+0.619** |
| ≥2.0 | 0.500 | 0.500 | 0.000 (same) |

Adaptive is a no-regret default — it matches fixed at SNR ≥ 2.0
(minimum clamp of 1.0) and substantially improves low-SNR performance.

**Scaled L1 for Larger Graphs**

A `notears_lambda1_adaptive` flag scales lambda1 by `sqrt(n_nodes/10)`
to provide stronger sparsity pressure at larger graph sizes. A 24-run
sweep (5, 10, 20 nodes × NOTEARS/SoftPriorNOTEARS) showed **no effect**
— the 20-node degradation is caused by over-thresholding
(w_threshold=0.3), not insufficient L1. The auto-threshold fix addresses
this more directly.

**Sachs Real-Data Benchmark**

A real-data loader was implemented for the Sachs protein-signalling
dataset (11 nodes, 853 observational samples, 17 consensus edges),
downloaded from bnlearn.com. A 51-run comparison sweep across all 5
algorithms (3 seeds each) was completed:

| Algorithm | w_thr | adjF1 | oriF1 | SHD | Edges |
|-----------|:-----:|:-----:|:-----:|:---:|:-----:|
| **SoftPriorGES** | 0.3 | **0.480** | 0.160 | 17 | 8.0 |
| **NOTEARS w_thr=0.0** | 0.0 | 0.472 | **0.268** | 55 | 110 |
| **SoftPriorNOTEARS w_thr=0.0** | 0.0 | 0.472 | **0.268** | 55 | 110 |
| **NOTEARS w_thr=0.1** | 0.1 | 0.435 | 0.000 | 18 | 6.0 |
| **PC** | 0.3 | 0.211 | 0.211 | 15 | 2.0 |
| GES | — | 0.000 | 0.000 | 0 | 0.0 |

Key findings:
- SoftPriorGES gives the best adjF1 (0.48), always finding the same
  8/17 consensus edges regardless of hyperparameters.
- NOTEARS at w_thr=0.0 gives the best oriF1 (0.27) but produces a
  fully dense graph (110 edges, SHD=55).
- Performance is substantially lower than on synthetic data at similar
  scale (10-node synthetic best adjF1 = 0.74), reflecting real-world
  non-linearities and measurement noise.
- The pipeline now generalises to real data and all algorithms run
  with the same interface as synthetic experiments.

**GES Crash Fix (causallearn NumPy 2.x incompatibility)**

GES was crashing on all datasets (synthetic and real) with a
`TypeError: only 0-dimensional arrays can be converted to Python
scalars` in `LocalScoreFunction.py`. The root cause: NumPy 2.x
returns `(1,1)` matrices from `yX @ XX_inv @ yX.T` where NumPy 1.x
returned scalars. Fixed by replacing `float(...)` with `(.item())`
at two call sites. GES now runs on all datasets (2 edges on Sachs,
competitive on synthetic).

**NOTEARS Top-K Edge Ranking**

A `notears_top_k_edges` parameter was added to both `run_notears`
and `run_soft_prior_notears`. When set, the *k* edges with the
largest absolute weight are retained regardless of threshold,
producing a sparse graph with exactly *k* edges. This is useful
when the number of true edges is known (e.g., Sachs has 17 consensus
edges). Internally, the optimisation uses `w_threshold=0.0` to
preserve the full weight distribution for ranking.

**Ensemble Consensus (`src/utils/ensemble.py`)**

A new module that combines adjacency matrices from multiple
algorithm outputs into a single consensus estimate. Supports three
strategies: `"majority"` (edge kept by ≥ half of algorithms),
`"intersection"` (all), and `"union"` (any). Designed as a general
tool — works with any combination of algorithm results on any
dataset.

**Results Summary**

| Dataset | Best individual | adjF1 | Best ensemble | adjF1 |
|---------|----------------|:-----:|--------------|:-----:|
| Synthetic 10-node | SoftPriorGES | 0.655 | SPG + SPNOTEARS top-17 | 0.684 |
| Sachs (real) | SoftPriorGES | 0.480 | Boot0.4 + NOTEARS top-10 | **0.606** |

The ensemble (SoftPriorGES + NOTEARS top-10, majority) remains the
best cross-dataset configuration (tested on both synthetic and Sachs):
- Synthetic 10-node: adjF1 **0.656**, oriF1 0.234
- Sachs: adjF1 **0.606**, oriF1 0.121
- Average adjF1: **0.631** (+11% over SoftPriorGES alone)

On Sachs data alone, **Bootstrap SPG (thr=0.4) + NOTEARS top-10**
achieves the same adjF1 (0.606) with **2.3× better orientation**
(oriF1 0.278 vs 0.121) — see below.

**Additional Sachs Experiments (2026-06-03)**

Three follow-up experiments on Sachs data:

| Experiment | Best config | adjF1 | oriF1 | Key finding |
|------------|-------------|:-----:|:-----:|-------------|
| **Bootstrap stability** (SoftPriorGES, 100 resamples) | Boot0.4 + NT10 | **0.606** | **0.278** | Bootstrap skeleton improves orientation; NOTEARS fills missing edges |
| **NOTEARS sign orientation** | N/A | — | 0.000 | Weight signs destroy all directional signal |
| **BIC-driven top-k** | BIC(k=20) + SPG | 0.500 | 0.108 | BIC selects k=20; worse than fixed top-10 ensemble |

All experiments, ablation studies, and improvements are now complete.

**Thesis**

The final thesis has been written in two formats:
- **`thesis.docx`** — Full MSc thesis (Word format) derived from `thesis.md`, including 6 chapters, appendices, references, and all result tables/figures. This is the submission-ready version.
- **`thesis_latex/thesis.tex`** — IEEE conference-paper adaptation in LaTeX (for publication, not submission).

The thesis covers: Introduction, Related Work, Methodology (data generation, prior modelling, algorithm design, experiment configuration), Results (noise sensitivity, prior quality, threshold optimisation, scaling behaviour, real-data validation, ablation studies), Discussion, and Conclusion.

**Repository**

All code is on GitHub: trijitadhikary/QMUL-MSc-PROJECT-2025-26

**Final Status: COMPLETE**

The project is finished. All 15 experiment sweeps (~3,089 runs), 7 ablation studies, Sachs real-data validation, ensemble methods, and the thesis document have been completed and delivered.
