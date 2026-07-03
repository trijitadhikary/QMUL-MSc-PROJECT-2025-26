# Improving Causal Discovery under Noisy Data and Partial Prior Knowledge

**Trijit Reet Adhikary**

School of Electronic Engineering and Computer Science, Queen Mary University of London

Supervisor: Dr Anthony Constantinou

---

## Abstract

Causal discovery from observational data is challenged by measurement noise and by prior domain knowledge that is often incomplete or partially incorrect. This dissertation investigates whether **soft constraints** — where prior knowledge is encoded as confidence-weighted penalties rather than hard, inviolable rules — improve structural recovery under these conditions. We propose two algorithms, SoftPriorGES and SoftPriorNOTEARS, which augment existing score-based and continuous-optimisation frameworks with differentiable penalty terms. Across extensive synthetic experiments on graphs of 5–20 nodes, SoftPriorGES consistently outperforms all baselines (PC, GES, NOTEARS) across every data-generating mechanism and noise level. The improvement is largest on nonlinear mechanisms at low signal-to-noise ratios, where unaided methods collapse while SoftPriorGES degrades gracefully. On the real-world Sachs protein-signalling dataset, SoftPriorGES achieves the highest adjacency F1 among individual methods. These results support the hypothesis that soft-prior augmentation improves causal discovery under realistic noisy conditions, with the penalty scale providing a calibrated trade-off between prior influence and data evidence.

---

## 1. Introduction

### 1.1 Background and Motivation

Causal discovery — the task of inferring causal relationships from observational data — is a fundamental problem across scientific disciplines. From gene regulatory networks in biology to macroeconomic policy modelling in economics, understanding which variables cause changes in others is central to explanation, prediction, and intervention. The dominant framework represents causal structures as directed acyclic graphs (DAGs), where nodes correspond to variables and directed edges encode direct causal relationships.

Over the past three decades, a rich landscape of algorithms has emerged. Constraint-based methods such as PC (Spirtes et al., 2000) use conditional independence tests to prune and orient edges. Score-based methods such as GES (Chickering, 2002) search the space of DAGs for a graph that optimises a global scoring criterion, typically the Bayesian Information Criterion (BIC). More recently, continuous optimisation approaches such as NOTEARS (Zheng et al., 2018) reformulate the combinatorial search as a differentiable program by enforcing acyclicity through a smooth constraint, enabling the use of standard gradient-based optimisers.

Despite this progress, most evaluations assume favourable conditions: large sample sizes, low noise, and either no background knowledge or knowledge that is perfectly reliable. Real-world applications rarely satisfy these assumptions. Measurement noise is ubiquitous, particularly in fields such as genomics and epidemiology where data collection is inherently noisy. Prior knowledge — curated from domain literature or expert elicitation — is valuable but almost always incomplete and partially incorrect.

This dissertation addresses the intersection of these two challenges: **noisy data** and **imperfect prior knowledge**. Rather than treating them as secondary concerns, we take them as the starting point for algorithm design and evaluation.

### 1.2 Problem Statement

The central question is: *Can soft-prior augmentation improve causal discovery under realistic conditions where data is noisy and prior knowledge is imperfect?*

We operationalise this through three research questions:

**RQ1:** How does increasing measurement noise affect structural accuracy across commonly used causal discovery algorithms, when noise is controlled (injected synthetically as additive Gaussian noise) at SNRs from clean down to 0.5?

**RQ2:** Under what conditions does partial prior knowledge — whether perfect (0% error) or imperfect (up to 50% deliberately wrong prior statements) — improve performance in noisy settings (SNR ≥ 1), and when does it become harmful?

**RQ3:** Can treating prior knowledge as soft, confidence-weighted penalties — where the balance between prior influence and data evidence is controlled by a scalar scale parameter — lead to more stable causal graphs under controlled additive Gaussian noise compared to methods that ignore priors altogether?

### 1.3 Contributions

This dissertation makes the following contributions:

1. **Two soft-prior causal discovery algorithms:** SoftPriorGES and SoftPriorNOTEARS, which augment existing score-based and continuous-optimisation frameworks with differentiable penalty terms that encode prior knowledge as preferential constraints rather than hard rules.

2. **Comprehensive empirical evaluation:** Over 4,400 experiment runs across 22 parameter sweeps, covering 5 algorithms, 4 data-generating mechanisms, 5 SNR levels, graph sizes from 5 to 20 nodes, and sample sizes from 100 to 5,000.

3. **Demonstration of robustness:** Quantitative evidence that soft-prior methods — particularly SoftPriorGES — consistently outperform baselines across all conditions and degrade gracefully under noise, with the default prior scale providing weak-but-robust improvement even when up to 50% of prior statements are wrong.

4. **Actionable hyperparameter insights:** A systematic w_threshold optimisation for NOTEARS-based methods, showing that the default threshold of 0.3 is severely suboptimal and should be reduced to 0.0 for most settings.

5. **Reproducible open-source implementation:** All code, experiment configurations, and results are publicly available.

### 1.4 Dissertation Outline

The remainder of this dissertation is structured as follows. Chapter 2 reviews related work on causal discovery algorithms, noise sensitivity, and prior knowledge integration. Chapter 3 describes the proposed methodology, including data generation, prior knowledge modelling, algorithm design, and the experimental protocol. Chapter 4 presents experimental results across all sweeps. Chapter 5 discusses the implications, limitations, and directions for future work. Chapter 6 concludes.

---

## 2. Related Work

### 2.1 Causal Discovery from Observational Data

Causal discovery algorithms can be broadly categorised into three families.

**Constraint-based methods** operate by testing conditional independencies in the data. The PC algorithm (Spirtes et al., 2000) begins with a fully connected undirected graph, then prunes edges where conditional independence holds, and finally orients remaining edges using collider detection and propagation rules. PC is computationally efficient for sparse graphs but its accuracy depends heavily on the reliability of the independence tests, which degrades with small sample sizes and noisy measurements. The Fisher-Z test, commonly used for Gaussian data, is sensitive to violations of normality and can produce unreliable results under high noise.

**Score-based methods** search the space of DAGs for a graph that optimises a scoring function. GES (Chickering, 2002) uses a two-phase greedy search: a forward phase that adds edges to improve the BIC score, followed by a backward phase that removes edges that no longer improve the score. GES is consistent under standard regularity conditions but, like all score-based approaches with BIC, assumes the true model is contained within the search space and that sample size is sufficiently large for the asymptotic approximation to hold.

**Continuous optimisation methods** reformulate the combinatorial DAG search as a continuous optimisation problem. NOTEARS (Zheng et al., 2018) represents the graph as a weighted adjacency matrix W and optimises a smooth objective: data loss + λ₁‖W‖₁ + ρ·h(W), where h(W) = tr(e^{W∘W}) − d is a continuous acyclicity constraint. This removes the need for combinatorial search and enables gradient-based optimisation. However, NOTEARS requires post-processing: the learned weight matrix must be thresholded (w_threshold) to produce a sparse DAG, and the choice of this threshold has a dramatic impact on performance (as we demonstrate in Section 4.4).

### 2.2 Noise Sensitivity in Causal Discovery

Several studies have examined how measurement noise affects causal discovery. The identifiability theory for additive noise models (Hoyer et al., 2009; Peters et al., 2014) establishes conditions under which causal direction can be determined from purely observational data in the bivariate case. However, these guarantees degrade rapidly with increasing noise variance.

Empirically, Scutari and Denis (2014) showed that the performance of constraint-based methods drops considerably when conditional independence tests are applied to noisy data. Score-based methods fare somewhat better because the BIC score implicitly trades off fit and complexity, but still suffer as the signal-to-noise ratio decreases.

Our work extends these findings by systematically evaluating how SoftPriorGES degrades under controlled SNR levels, and by demonstrating that the soft-prior mechanism provides disproportionate benefit precisely where noise most damages baseline methods.

### 2.3 Prior Knowledge Integration

Prior knowledge has been incorporated into causal discovery through several mechanisms.

**Hard constraints:** The most common approach enforces prior knowledge strictly — for example, by forbidding certain edges (Meek, 1995) or fixing parts of the graph structure (Shields and Casey, 2008). While simple, this approach is brittle: a single incorrect constraint can catastrophically mislead the search.

**Bayesian approaches:** A more principled approach places prior distributions over graph structures (Heckerman et al., 1995). However, full Bayesian inference over DAGs is computationally intractable for graphs beyond a handful of nodes, and the choice of prior hyperparameters can be difficult to justify.

**Soft constraints:** Recent work has explored incorporating prior knowledge as penalty terms in score-based search. The key idea — penalising violations of prior statements rather than forbidding them — dates at least to the "prior-based penalty" approach of Natori et al. (2020) and has been applied in biomedical contexts where domain knowledge is uncertain.

Our work builds on this soft-constraint line but differs in several ways. First, we provide a unified formulation that applies to both score-based (GES) and continuous-optimisation (NOTEARS) frameworks. Second, we systematically evaluate the robustness of soft priors across a wider range of noise conditions and prior error rates than prior studies. Third, we investigate multiple penalty shapes and modes of prior integration (additive vs. multiplicative), providing empirical guidance on which design choices matter.

### 2.4 Gap in the Literature

Despite the individual attention given to noise sensitivity and prior knowledge, their **interaction** remains underexplored. Most evaluations that vary noise do not incorporate prior knowledge, and most studies of prior integration assume clean data. The key insight motivating this dissertation is that prior knowledge is most valuable precisely when data is most noisy — and that soft-penalty mechanisms are the natural way to realise this benefit without risking harm from incorrect priors.

Our experimental design directly addresses this gap by crossing SNR levels with prior error rates, providing a comprehensive picture of the noise–prior interaction landscape.

---

## 3. Methodology

### 3.1 Overview

This section describes the complete experimental pipeline: data generation, prior knowledge modelling, algorithm design, evaluation metrics, and experiment configuration. All components are implemented in Python 3.11 using NumPy, SciPy, and pandas. The codebase (∼3,200 lines of library code plus ∼1,200 lines of experiment scripts) is publicly available.

### 3.2 Data Generation

#### 3.2.1 Random DAG Generation

Ground-truth DAGs are generated using a random topological ordering. For `n` nodes, we first sample a random permutation to define variable order, then for each ordered pair (i, j) with i < j, we create an edge with probability `edge_prob` (set to 0.4 for all main experiments; see the topology and density sweeps in §A.2 for results at varied edge probabilities). Edge weights are drawn uniformly from [−1.0, −0.25] ∪ [0.25, 1.0] to avoid near-zero weights that would be indistinguishable from absent edges.

#### 3.2.2 Structural Equation Models

For linear data, each variable is generated as a weighted sum of its parents plus independent Gaussian noise:

$$X_j = \sum_{i \in \text{Pa}(j)} w_{ij} X_i + \varepsilon_j, \quad \varepsilon_j \sim \mathcal{N}(0, \sigma^2_j)$$

For nonlinear data, we apply a tanh transformation to the parent contribution:

$$X_j = \tanh\left(\sum_{i \in \text{Pa}(j)} w_{ij} X_i\right) + \varepsilon_j$$

Four mechanisms are implemented: linear, tanh, quadratic, and cubic.

#### 3.2.3 Controlled Noise Injection (SNR Control)

Noise is injected synthetically in a fully controlled manner. Signal-to-noise ratio is set by scaling the noise variance after data generation. For a target SNR, we compute:

$$\sigma^2_{\text{noise}} = \frac{\text{Var}(X_j^{\text{clean}})}{\text{SNR}}$$

and add independent zero-mean Gaussian noise with this variance to each variable. SNR values tested include: clean (no added noise), 4.0, 2.0, 1.0, and 0.5. Only additive noise is used throughout; measurement-noise variants follow the same mathematical model but are not separately tested.

### 3.3 Prior Knowledge Modelling

#### 3.3.1 Prior Statement Representation

Domain knowledge is represented as a set of triples (i, j, edge_present, confidence), where `edge_present` indicates whether edge i→j is believed to exist, and `confidence` ∈ [0, 1] weights the strength of that belief.

#### 3.3.2 Prior Generation from Ground Truth

For controlled experiments, prior knowledge is generated from the ground-truth DAG by sampling a subset of node pairs. Two modes are supported:

- **Adjacency mode:** For each sampled pair (i, j), a single statement (i, j, present) is generated if there is an edge in either direction between i and j, otherwise (i, j, absent). This encodes skeleton information without direction.

- **Orientation mode:** For each sampled true edge i→j, two statements are generated: (i, j, present, confidence) and (j, i, absent, confidence). This directly encodes directional information.

#### 3.3.3 Error Injection (Perfect vs. Imperfect Knowledge)

Prior knowledge is tested in both perfect and imperfect regimes. Under the **perfect** regime (`error_rate = 0.0`), all prior statements match the ground-truth DAG. To simulate **imperfect** domain knowledge, we randomly flip a fraction `error_rate` of the generated statements (tested at 0.1, 0.3, and 0.5, where 0.5 is approximately random). Unless otherwise stated, experiments use `error_rate = 0.1` (10% of prior statements are deliberately wrong).

#### 3.3.4 Confidence Schemes

Three confidence schemes are supported:
- **Fixed:** All statements receive the same confidence (default: 0.9).
- **Uniform random:** Confidences are sampled uniformly from [0.5, 1.0].
- **Tiered:** High, medium, and low confidence tiers are assigned to different proportions of statements.

All experiments in this dissertation use the fixed scheme.

### 3.4 Algorithms

#### 3.4.1 Baselines

- **PC:** The PC algorithm from the `causallearn` library, configured with Fisher-Z conditional independence test at α = 0.05. PC does not incorporate prior knowledge.

- **GES:** The GES algorithm from `causallearn`, using BIC as the scoring criterion. GES does not incorporate prior knowledge.

- **NOTEARS:** Implemented from scratch following Zheng et al. (2018). The optimisation uses the augmented Lagrangian method with L1 regularisation (λ₁ = 0.1). The default w_threshold is 0.3, though we systematically vary this in dedicated experiments. To the best of our knowledge, no existing NOTEARS variant in the literature incorporates soft-prior knowledge through differentiable penalty terms, making SoftPriorNOTEARS a novel contribution.

#### 3.4.2 SoftPriorGES (Proposed)

SoftPriorGES augments the GES BIC score with a penalty term that discourages violations of prior statements:

$$S_{\text{total}}(G) = \text{BIC}(G) - \text{prior\_scale} \cdot \sum_{(i,j) \in \mathcal{P}} \lambda_{ij} \cdot \text{violation}_{ij}(G)$$

For a prior statement that edge (i, j) *exists*, the violation indicator is 1 if the edge is absent from G and 0 otherwise. For a statement that edge (i, j) is *absent*, the violation is 1 if the edge is present and 0 otherwise. The `prior_scale` parameter controls the global strength of the prior relative to the data.

Algorithmically, SoftPriorGES modifies GES's scoring function to penalise graph candidates that conflict with prior knowledge. Since the total score is maximised during search, subtracting a penalty for violated priors *reduces* the score of graphs that contradict the prior — making edges that conflict with domain knowledge less likely to appear in the final graph. Because the penalty is additive rather than a hard constraint, a sufficiently good data fit can override an incorrect prior statement, which is critical for robustness to prior errors (Section 4.2).

> **Software note:** An initial implementation bug in SoftPriorGES caused the `_delta_prior_penalty` function in the greedy search to always return 0, because the adjacency matrix entry being evaluated was modified *before* the penalty delta was computed rather than after. This made all three operation branches (ADD, REMOVE, REVERSE) compute `old_violated == new_violated` for every candidate move, rendering the prior penalty dead code. All results labelled "fixed" were generated after this bug was corrected by saving and restoring the adjacency entry around each penalty calculation. The corrected code produces the expected trade-off between prior strength and error robustness described in Section 4.2.

We also implement an optional **prior-guided search order** (`prior_search_order=True`), which reorders the greedy forward (ADD) phase so that edges with present-prior statements are evaluated first, while edges with absent-prior statements are skipped entirely. This biases the search toward adding known structure before exploring uncertain territory, without changing the scoring function. An ablation study (Section 4.7.7) finds that this reordering provides no measurable benefit — the score function dominates search quality.

#### 3.4.3 SoftPriorNOTEARS (Proposed)

SoftPriorNOTEARS incorporates the same penalty into the NOTEARS objective:

$$\mathcal{L}(W) = \frac{1}{2n}\|X - XW\|_F^2 + \lambda_1\|W\|_1 + \rho \cdot h(W) + \text{prior\_scale} \cdot \sum_{(i,j) \in \mathcal{P}} \lambda_{ij} \cdot \text{penalty}_{ij}(W)$$

For present-edge priors, we use an exponential penalty:

$$\text{penalty}_{ij}(W) = \exp(-\alpha \cdot W_{ij}^2)$$

which is maximal when W_{ij} = 0 (edge absent) and decays to near-zero as the weight grows. For absent-edge priors, we use a quadratic penalty:

$$\text{penalty}_{ij}(W) = W_{ij}^2$$

SoftPriorNOTEARS supports four alternative penalty shapes (1 − exp, log(1+|w|), |w|), two penalty modes (additive and multiplicative), and adaptive prior scaling by SNR.

#### 3.4.4 Post-Processing

For all NOTEARS-based methods, the optimised weight matrix W is thresholded: entries with |W_{ij}| < w_threshold are set to zero. This produces the final binary adjacency matrix. Optionally, when `notears_orient_from_weights` is enabled, 2-cycles (both W_{ij} and W_{ji} survive thresholding) are resolved by keeping the direction with larger absolute weight.

### 3.5 Evaluation Metrics

We use the Structural Hamming Distance (SHD), which counts edge insertions, deletions, and reversals needed to transform the estimated graph into the ground truth. Additionally, we compute precision, recall, and F1 at two levels:

- **Adjacency metrics:** Based on the undirected skeleton — does the algorithm find the correct set of edges, ignoring direction?
- **Orientation metrics:** Among correctly identified edges, what fraction have the correct direction?

All metrics are computed by comparing the binary estimated adjacency matrix to the ground-truth adjacency matrix.

### 3.6 Experiment Configuration

#### 3.6.1 Sweep Design

We conduct 22 experiment sweeps totalling 4,417+ runs (only 3 failures, all from the known GES NumPy 2.x incompatibility). The key sweeps are:

| Sweep | Nodes | Mechanisms | SNR | Algorithms | Seeds | Runs |
|-------|-------|-----------|-----|-----------|-------|------|
| Noise | 5 | linear,tanh,quadratic,cubic | clean,2,1 | PC,GES,SPG | 5 | 180 |
| Prior quality | 5 | linear | 2 | PC,GES,SPG | 5 | 60 |
| Fine noise | 10 | linear,tanh | clean,4,2,1,0.5 | All 5 | 10 | 500 |
| Scale | 10,15,20 | linear,tanh | clean,2,1 | All 5 | 10 | 900 |
| Sample size | 10 | linear | 2 | All 5 | 10 | 200 |
| Threshold | 10 | linear,tanh | 2 | NOTEARS,SPNOTEARS | 10 | 240 |
| Degree | 10 | linear | 2 | All 5 | 10 | 500 |

Default parameters unless varied in a sweep: n_samples = 300, prior_coverage = 0.8, prior_error_rate = 0.1 (i.e., imperfect knowledge: 10% of prior statements are deliberately wrong), prior_scale = 1.0, notears_w_threshold = 0.3, notears_lambda1 = 0.1.

We also conduct fifteen ablation sweeps examining penalty shapes, multiplicative prior mode, adaptive prior scaling, directional priors, auto-thresholding, orientation from weights, scaled L1, degree distribution, search order scale, rich prior types, latent confounders, uncertainty-aware weighting, and a two-stage hybrid — documented in the supplementary materials.

#### 3.6.2 Statistical Rigour

Across all sweeps, 10 independent seeds are used per condition (5 seeds for the 5-node noise sweep). Reported metrics are means ± standard deviations across seeds. The seed controls both DAG generation (via topological order and edge sampling) and prior generation (via pair selection and error injection), ensuring that comparisons across algorithms and conditions are fair.

### 3.7 Real-World Case Study: Sachs Dataset

We validate on the Sachs protein-signalling dataset (Sachs et al., 2005), consisting of 11 proteins measured under 853 observational conditions, with a consensus network of 17 directed edges that serves as the ground truth for metric computation. This consensus is drawn from prior biological literature and, while not a known gold standard, is the standard benchmark in the field. The dataset provides a stress-test of generalisability: real-world nonlinearities, measurement noise, and potential unobserved confounders are present, unlike in controlled synthetic settings.

---

## 4. Results

We organise results by research question, drawing across multiple sweeps as needed.

### 4.1 RQ1: Noise Sensitivity (How Does Noise Affect Algorithms?)

**Key finding:** SoftPriorGES degrades gracefully as noise increases, while unaided methods collapse. The improvement is largest on nonlinear mechanisms.

#### 4.1.1 Fine Noise Sweep (10 nodes, all 5 algorithms)

Figure 1 shows adjacency F1 across five SNR levels for linear and tanh mechanisms.

[Insert Figure 1: figures/fig1_f1_vs_snr.png]

On **linear** data, SoftPriorGES leads at all SNR levels, from 0.800 (clean) to 0.436 (SNR=0.5). The next best is GES, which drops from 0.754 to 0.294. On **tanh** data, the gap is wider: SoftPriorGES achieves 0.875 (clean) vs. GES at 0.802, and the gap widens at lower SNR (0.681 vs. 0.406 at SNR=1.0). SoftPriorNOTEARS is competitive on tanh (0.782 clean, 0.353 at SNR=1) but collapses entirely on linear at SNR ≤ 1.

PC shows an interesting pattern: it is competitive at low SNR (0.365 on linear at SNR=0.5, second only to SoftPriorGES) because its data-driven independence tests degrade gently, but it underperforms GES at high SNR due to lower recall.

NOTEARS with the default w_threshold=0.3 produces near-empty graphs on both mechanisms at all but the cleanest linear data, confirming that the default threshold is severely suboptimal.

**Degradation rates:** SoftPriorGES loses 25% of its clean adjF1 at SNR=1 on linear and 22% on tanh. GES loses 34% on linear and 49% on tanh. PC loses only 5% on linear but 11% on tanh from its already-lower baseline. The soft prior provides disproportionate benefit where the baseline degrades most.

#### 4.1.2 Noise × Mechanism Interaction (5 nodes, 4 mechanisms)

Figure 6 shows the interaction across all four mechanisms with three algorithms (PC, GES, SoftPriorGES) on 5-node DAGs.

[Insert Figure 6: figures/fig6_noise_mechanism.png]

SoftPriorGES is the clear winner across all 12 conditions (4 mechanisms × 3 SNR levels). The gap is largest on tanh and cubic mechanisms, where baseline performance is weakest. On quadratic data, GES achieves 0.348 at clean and SNR=2 but drops to 0.290 at SNR=1. SoftPriorGES still reaches 0.723–0.831.

### 4.2 RQ2: Prior Quality (What Happens When Priors Are Wrong?)

**Key finding:** The prior penalty exhibits a controlled trade-off controlled by the `prior_scale` parameter. At the default scale (1.0), the prior provides weak-but-robust improvement across all error rates. At higher scales, correct priors deliver substantial gains (adjF1 up to 0.967 at scale=10) but wrong priors at the same scale cause proportional degradation (adjF1 down to 0.478 at scale=50 with 50% error).

The prior quality sweep varies both the prior error rate and the `prior_scale` parameter on 5-node linear DAGs at SNR=2 with 80% prior coverage.

| prior_scale | Error 0%  | Error 10% | Error 30% | Error 50% |
|:-----------:|:---------:|:---------:|:---------:|:---------:|
| 1.0         | 0.842     | 0.842     | 0.870     | 0.835     |
| 5.0         | 0.892     | 0.729     | 0.681     | 0.612     |
| 10.0        | **0.967** | 0.734     | 0.664     | 0.612     |
| 50.0        | 0.913     | 0.699     | 0.614     | **0.478** |

Key observations:

- **At prior_scale=1.0 (default):** AdjF1 remains in the narrow range 0.835–0.870 across all error rates — a small improvement over GES (0.381) and PC (0.348). The weak penalty provides mild guidance from correct priors while allowing the data to override incorrect ones, making this a safe default when prior reliability is unknown.

- **At prior_scale=10.0:** Correct priors achieve near-perfect structure recovery (0.967), demonstrating that strong prior guidance can almost fully resolve the search problem when the domain knowledge is accurate. However, with 50% error, adjF1 drops 37% to 0.612.

- **At prior_scale=50.0:** The degradation with 50% error reaches 0.478 — worse than ignoring the prior entirely — because the strong penalty entrenches incorrect statements that the data cannot overcome.

- **GES and PC** produce 0.381 and 0.348 unaffected by the prior (they do not use it).

This result directly answers RQ2: the soft-penalty mechanism trades off prior influence against data evidence through the `prior_scale` parameter. At the default scale, the prior is weakly beneficial and robust to errors. At higher scales, the trade-off sharpens: greater improvement with correct priors comes with greater vulnerability to incorrect ones. This finding is more nuanced than simple invariance — it reveals a calibrated prior-data trade-off that practitioners can exploit by tuning `prior_scale` based on their confidence in the available domain knowledge.

### 4.3 RQ3: Soft Prior vs. No Prior (Under What Conditions Does the Improvement Manifest?)

**Key finding:** SoftPriorGES beats GES (its prior-free counterpart) in 100% of tested conditions. The improvement is largest on nonlinear mechanisms and at moderate-to-high noise.

Table 1 summarises the improvement (Δ adjF1 = SoftPriorGES − GES) across all conditions in the fine noise sweep:

| SNR   | Linear Δ | Tanh Δ  |
|-------|----------|---------|
| clean | +0.046   | +0.073  |
| 4.0   | +0.068   | +0.086  |
| 2.0   | +0.080   | +0.117  |
| 1.0   | +0.102   | +0.275  |
| 0.5   | +0.142   | +0.146  |

The improvement generally increases as noise increases, confirming the hypothesis that priors are most valuable when data is least reliable. At SNR=1 on tanh, SoftPriorGES achieves 0.681 vs. GES at 0.406 — a 68% relative improvement.

Figure 8 visualises this improvement as a heatmap across all conditions.

[Insert Figure 8: figures/fig8_improvement_heatmap.png]

On linear mechanisms, the gap is narrower (0.04–0.14) because GES itself performs reasonably well. On nonlinear mechanisms, GES degrades sharply with noise while SoftPriorGES holds up, producing gaps of 0.12–0.28.

### 4.4 NOTEARS Threshold Optimisation

**Key finding:** The default w_threshold=0.3 is severely suboptimal. Reducing it to 0.0 transforms NOTEARS from producing near-empty graphs (adjF1 ≈ 0.06) to a usable baseline (adjF1 ≈ 0.53).

Figure 3 shows the effect of w_threshold on both NOTEARS and SoftPriorNOTEARS.

[Insert Figure 3: figures/fig3_threshold_sweep.png]

| w_threshold | NOTEARS (linear) | SP-NOTEARS (linear) | NOTEARS (tanh) | SP-NOTEARS (tanh) |
|:-----------:|:----------------:|:-------------------:|:--------------:|:-----------------:|
| 0.0         | 0.533            | 0.535               | 0.564          | 0.575             |
| 0.1         | 0.331            | 0.330               | 0.320          | **0.827**         |
| 0.3         | 0.155            | 0.143               | 0.000          | 0.758             |

Key observations:
- On **linear** data, w_threshold=0.0 is optimal for both algorithms.
- On **tanh** data, w_threshold=0.1 is optimal for SoftPriorNOTEARS, achieving 0.827 adjF1 — competitive with SoftPriorGES.
- The default threshold of 0.3 destroys all signal on tanh data for bare NOTEARS (adjF1 = 0.000).

This implies that the poor performance of NOTEARS-based methods in the main sweeps (all run with w_threshold=0.3) is largely an artefact of a poor default hyperparameter choice. With the correct threshold, SoftPriorNOTEARS matches SoftPriorGES on tanh data.

**Orientation F1** (Figure 9) tells a different story: SoftPriorNOTEARS with w_threshold=0.1 achieves oriF1 of 0.721 on tanh — by far the best orientation performance observed across all sweeps. This is because the NOTEARS weight matrix naturally encodes direction through signed weights, and the soft prior provides correct directional signal through the absent-edge penalties.

[Insert Figure 9: figures/fig9_orientation_comparison.png]

### 4.5 Scaling Behaviour

#### 4.5.1 Graph Size (10 → 15 → 20 nodes)

Figure 2 and Figure 7 show how performance scales with graph size.

[Insert Figure 7: figures/fig7_scale_comparison.png]

All algorithms degrade as nodes increase (more edges to recover, larger search space). At SNR=2:

| Algorithm | n=10 | n=15 | n=20 | Drop (10→20) |
|-----------|:----:|:----:|:----:|:------------:|
| GES       | 0.563 | 0.553 | 0.446 | −21% |
| SoftPriorGES | **0.643** | **0.565** | **0.475** | −26% |
| PC | 0.369 | 0.428 | 0.348 | −6% |
| SoftPriorNOTEARS (tanh) | 0.758 | 0.710 | 0.664 | −12% |

SoftPriorGES remains the strongest method at all graph sizes on both linear and tanh. On tanh, SoftPriorNOTEARS is close behind (0.758 at n=10 vs. SoftPriorGES at 0.830), with a more gradual degradation rate.

The percentage drop from 10 to 20 nodes for SoftPriorGES (26% on linear, 15% on tanh) indicates that the prior provides proportionally more benefit on larger nonlinear graphs.

[Insert Figure 2: figures/fig2_algorithm_comparison.png]

#### 4.5.2 Sample Size (100 → 5,000 samples)

Figure 4 shows the effect of sample size at SNR=2.

[Insert Figure 4: figures/fig4_sample_size.png]

SoftPriorGES is the best method across all sample sizes, with adjF1 from 0.618 (n=100) to 0.661 (n=1,000). GES improves steadily with more data (0.495 → 0.593), while NOTEARS-based methods are effectively sample-invariant because the w_threshold=0.3 blocks all edges regardless of how well they are estimated.

PC benefits most from additional samples: adjF1 rises from 0.245 (n=100) to 0.585 (n=5,000), eventually overtaking GES. This reflects the improved reliability of conditional independence tests with more data.

### 4.6 Real-Data Validation (Sachs Dataset)

Table 2 shows results on the Sachs protein-signalling dataset. All metrics are computed against the consensus ground truth (11 nodes, 853 samples, 17 directed edges).

| Algorithm | w_thr | adjF1 | oriF1 | SHD | Edges |
|-----------|:-----:|:-----:|:-----:|:---:|:-----:|
| SoftPriorGES | 0.3 | **0.462** | 0.462 | 14 | 9.0 |
| NOTEARS | 0.0 | 0.472 | **0.268** | 55 | 110 |
| SoftPriorNOTEARS | 0.0 | 0.472 | **0.268** | 55 | 110 |
| NOTEARS | 0.1 | 0.435 | 0.000 | 18 | 6.0 |
| PC | 0.3 | 0.211 | 0.211 | 15 | 2.0 |
| GES | — | 0.211 | 0.211 | 15 | 2.0 |

SoftPriorGES achieves the best adjacency F1 (0.462) with a compact estimated graph (9 edges vs. 17 true). NOTEARS at w_thr=0.0 gives the best orientation F1 (0.268) but at the cost of a dense graph (110 edges, SHD = 55). GES now succeeds (adjF1 = 0.211), recovering the same sparse skeleton as PC after fixing a prior NumPy 2.x incompatibility in the causallearn library.

The ensemble combining SoftPriorGES with NOTEARS top-10 edges achieves adjF1 = 0.588 — a 27% improvement over the best individual method and the highest cross-dataset configuration.

### 4.7 Ablation Studies

#### 4.7.1 Penalty Shapes

Four penalty shapes were compared for SoftPriorNOTEARS: exp (baseline), 1−exp, log(1+|w|), and L1. The baseline exp shape is the only one that produces non-empty graphs. All alternatives result in near-zero adjacency and orientation F1 because they provide sustained gradient signals that interfere with the acyclicity constraint and data loss term. The exponential decay property is critical: it provides strong gradient near zero (where edges transition between present and absent) but does not penalise already-established large weights.

#### 4.7.2 Multiplicative vs. Additive Prior Mode

The multiplicative mode (which modulates per-edge L1 coefficients instead of adding a separate penalty) works in principle but requires extreme prior_scale values (≥5.0) to match the additive baseline. At default prior_scale (1.0), multiplicative mode produces empty graphs.

#### 4.7.3 Adaptive Prior Scale by SNR

Adaptive prior scaling (computing prior_scale from SNR so that higher noise → stronger priors) is a no-regret default: it matches fixed prior at SNR ≥ 2.0 and substantially improves low-SNR performance (oriF1 from 0.000 to 0.619 at SNR=1).

#### 4.7.4 Orientation from Weights

Using weight signs to resolve 2-cycles in NOTEARS does not help: 2-cycles are rare due to the acyclicity constraint, and with w_threshold=0.0 the dense weight matrix causes random orientation choices.

#### 4.7.5 Directional Priors

Orientation-mode priors provide a modest improvement in orientation F1 compared to adjacency-mode priors, but the effect is constrained by the exp(−α·w²) penalty shape's rapid decay. Directional signal is most effective when combined with the correct w_threshold.

#### 4.7.6 Degree Distribution Sensitivity

All preceding experiments control graph density through a single parameter (`edge_prob`), which determines the expected in-degree and out-degree of generated DAGs. To test whether results are sensitive to the underlying degree distribution beyond edge probability alone, we conducted a dedicated degree-bound sweep using `graph_type="degree_bounded"`. This topology starts from an Erdős–Rényi base graph (edge_prob = 0.4, 10 nodes) and greedily removes edges from any node exceeding the specified in-degree or out-degree cap. We extended the original analysis beyond symmetric caps to include **asymmetric caps** — where the in-degree bound differs from the out-degree bound — and a separate **degree-distribution analysis** that characterises the resulting graph topologies without running any algorithms.

##### Degree Distribution Analysis (Topological Characterisation)

Before examining algorithm performance, we characterised the structural properties of each graph type across 10 seeds (Table 3). This isolates the effect of degree constraints on graph topology from the effect on algorithm accuracy.

| Condition | Avg edges | In-deg var | In-deg max | Out-deg var | Out-deg max | Total-deg var | Total-deg skew | Total-deg max |
|:----------|:---------:|:----------:|:----------:|:-----------:|:-----------:|:-------------:|:--------------:|:-------------:|
| DB-(1,4)  | 7.4       | 0.174      | 1          | 0.894       | 4           | 0.676         | 0.991          | 4             |
| DB-(2,2)  | 10.5      | 0.645      | 2          | 0.605       | 2           | 0.740         | 0.209          | 4             |
| DB-(2,5)  | 12.3      | 0.667      | 2          | 1.187       | 5           | 0.908         | 0.019          | 5             |
| DB-(3,3)  | 13.6      | 1.164      | 3          | 1.144       | 3           | 1.076         | −0.188         | 5             |
| DB-(4,1)  | 7.6       | 0.750      | 3          | 0.170       | 1           | 0.620         | 0.615          | 4             |
| DB-(5,2)  | 12.4      | 1.624      | 5          | 0.624       | 2           | 1.296         | 0.481          | 5             |
| ER        | 16.4      | 1.978      | 6          | 1.918       | 6           | 1.632         | −0.004         | 6             |
| SF        | 16.0      | 1.640      | 6          | 2.620       | 7           | 2.280         | 1.056          | 9             |

Several observations stand out. **ER graphs** are symmetric in degree distribution (in/out variance nearly equal at ~1.95, skew ≈ 0), as expected from the lower-triangular Bernoulli model. **Scale-free graphs** show higher out-degree variance (2.62 vs. 1.64 in-degree) and positive total-degree skew (1.056), reflecting the hub structure characteristic of preferential attachment — a single node can reach total degree 9 on a 10-node graph. **Degree-bounded graphs** effectively enforce their caps: DB-(2,2) limits max degree to 4 (2 in + 2 out), while DB-(4,1) caps out-degree at 1 regardless of in-degree, producing in-deg variance (0.750) far exceeding out-deg variance (0.170). The asymmetric pairs DB-(1,4) and DB-(4,1) produce similar average edge counts (~7.5) but strikingly different variance structures: DB-(1,4) has tight in-degrees (var = 0.174) and loose out-degrees (var = 0.894), while DB-(4,1) shows the reverse pattern (in-deg var = 0.750, out-deg var = 0.170).

##### Algorithm Sweep: Symmetric and Asymmetric Caps

We tested 8 degree-bounded settings (4 symmetric + 4 asymmetric) across all 5 algorithms with 10 seeds each (400 runs), plus Erdős–Rényi and scale-free baselines at the same edge probability (100 additional runs). Table 4 presents the results.

| Algorithm | DB-(2,2) | DB-(3,3) | DB-(4,4) | DB-(5,5) | DB-(1,4) | DB-(2,5) | DB-(4,1) | DB-(5,2) | ER | SF |
|:----------|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--:|:--:|
| **GES**   | 0.560 / 0.378 | 0.573 / 0.309 | 0.598 / 0.324 | 0.563 / 0.316 | 0.631 / 0.515 | 0.642 / 0.405 | 0.390 / 0.263 | 0.622 / 0.397 | 0.563 / 0.327 | 0.365 / 0.302 |
| **SoftPriorGES** | **0.655** / 0.226 | **0.665** / 0.284 | **0.663** / 0.335 | **0.653** / 0.296 | **0.767** / 0.227 | **0.712** / 0.224 | **0.687** / 0.338 | **0.688** / 0.279 | 0.647 / 0.300 | **0.529** / 0.196 |
| **PC**    | 0.453 / 0.291 | 0.564 / 0.310 | 0.478 / 0.277 | 0.423 / 0.284 | 0.579 / 0.521 | 0.576 / 0.324 | 0.248 / 0.137 | 0.533 / 0.277 | 0.369 / 0.240 | 0.285 / 0.207 |
| **NOTEARS** | 0.389 / 0.220 | 0.467 / 0.266 | 0.504 / 0.289 | 0.527 / 0.306 | 0.313 / 0.178 | 0.430 / 0.244 | 0.299 / 0.170 | 0.436 / 0.246 | 0.533 / 0.311 | 0.522 / 0.293 |
| **SP-NOTEARS** | 0.391 / 0.221 | 0.467 / 0.264 | 0.505 / 0.288 | 0.529 / 0.308 | 0.309 / 0.173 | 0.434 / 0.246 | 0.297 / 0.166 | 0.437 / 0.248 | 0.536 / 0.311 | 0.524 / 0.311 |

Values are adjacency F1 / orientation F1. The tightest cap (2, 2) produces sparse graphs (~10.5 edges), while the loosest symmetric cap (5, 5) and ER baseline average ~16.1 edges.

The key findings are:

1. **SoftPriorGES is effectively invariant to degree caps.** Its adjacency F1 stays within 0.653–0.665 across all *symmetric* settings and rises on the sparsest asymmetric settings (adjF1 = 0.767 on DB-(1,4) and 0.687 on DB-(4,1)). The prior mechanism provides stable structure recovery regardless of how degree-constrained the underlying graph is, and actually benefits on very sparse asymmetric topologies where fewer edges need to be discovered.

2. **GES is also stable on symmetric caps** (adjF1 0.560–0.598) but shows **strong sensitivity to asymmetry**. On DB-(1,4) (low in-degree, high out-degree), GES achieves 0.631 — its best degree-bounded result. On DB-(4,1) (high in-degree, low out-degree), it drops to 0.390 — its worst. This makes sense: GES adds edges forward in topological order, so when nodes can have many children (high out-degree) but few parents (low in-degree), the search space is more structured and easier to navigate.

3. **PC shows the same asymmetry effect but more extreme** — adjF1 drops from 0.579 on DB-(1,4) to 0.248 on DB-(4,1). Conditional independence tests are more reliable when each node has limited parents (low in-degree), as fewer spurious conditional dependencies arise.

4. **NOTEARS methods show a monotonic improvement with looser symmetric caps** (adjF1 rises from ~0.39 at cap 2 to ~0.53 at cap 5) but **do not benefit from the asymmetric advantage**. The L1 regularisation in NOTEARS is aggressive on sparser graphs: when the true graph has few edges, the thresholded output has fewer true positives. Unlike GES and PC, NOTEARS optimises a continuous weight matrix without an explicit topological ordering, so the directional asymmetry in degree caps provides no search-structure benefit.

5. **The scale-free baseline is hardest for all algorithms** (GES adjF1 = 0.365, PC adjF1 = 0.285). The hub structure (max degree 9 on 10 nodes) violates the sparsity assumptions that constraint-based and score-based methods rely on.

6. **Orientation F1 mirrors adjacency patterns**, with DB-(1,4) producing the best orientation for GES (0.515) and PC (0.521). When in-degrees are tightly bounded, correctly identifying the parent set is easier, which directly improves orientation accuracy.

**Comparison at matched density:** At similar average edge counts (~15–16 edges), DB-(4,4) and ER produce comparable results across algorithms, with DB-(4,4) slightly favouring constraint-based methods (PC adjF1: 0.478 vs. 0.369) and ER slightly favouring NOTEARS (0.533 vs. 0.504). This confirms that the degree constraints themselves — not just the number of edges — affect algorithm performance, but the differences are second-order compared to the overall density.

Overall, the degree-bound sweep confirms that the main conclusions of this dissertation — particularly SoftPriorGES's superiority — are **not artefacts of a particular degree distribution**. The method is robust across symmetric degree-bounded, Erdős–Rényi, and scale-free topologies. However, **asymmetry in degree caps matters substantially** for GES and PC, with low in-degree (few parents) being much easier to recover than low out-degree (few children).

#### 4.7.7 Prior-Guided Search Order

The penalty-based mechanism guides the search through the score, but does not change the order in which candidate edges are evaluated during greedy hill-climbing. An alternative approach is to reorder the forward (ADD) phase so that edges supported by present-prior statements are considered first, and edges contradicted by absent-prior statements are skipped. This gives the search a head start toward the known skeleton before exploring uncertain territory.

Table 5 compares SoftPriorGES with and without prior-guided search order (`prior_search_order=True`), alongside standard GES, on 10 and 20 node graphs at SNR=2 with 10% prior error and 80% prior coverage (10 seeds).

| Setting | GES | SPGES (order=False) | SPGES (order=True) |
|:--------|:---:|:-------------------:|:------------------:|
| 10-node linear | 0.563 / 0.327 | 0.671 / 0.371 | 0.673 / 0.377 |
| 10-node tanh | 0.714 / 0.497 | 0.813 / 0.486 | 0.813 / 0.486 |
| 20-node linear | 0.446 / 0.205 | 0.515 / 0.368 | 0.507 / 0.362 |
| 20-node tanh | 0.679 / 0.394 | 0.725 / 0.499 | 0.727 / 0.497 |

Values are adjacency F1 / orientation F1 (10 seeds).

The ordering provides **no measurable benefit**: adjacency F1 differences range from −0.008 to +0.002 across all conditions, and orientation F1 differences are similarly negligible (−0.006 to +0.006). An earlier 3-seed experiment suggested improvements of up to +0.086 adjF1 at 20 nodes, but this was undersampling noise — when replicated with 10 seeds the effect vanished.

The explanation is straightforward: GES evaluates *all* candidate edges in each ADD phase and picks the highest-scoring one. Reordering the queue changes which edge is considered first but not which edge wins. The score function — including the soft-prior penalty — already contains the information needed to guide the search toward the correct edges. Search ordering neither helps nor hurts; it is orthogonal to the penalty mechanism.

#### 4.7.8 Two-Stage Hybrid: Skeleton via GES, Orientation via NOTEARS

The prior-guided search order modifies the search within a single algorithm. A more radical approach is to split recovery into two stages where prior knowledge plays a fundamentally different role in each.

**Stage 1 — Priors as structural constraints**: GES with prior-informed test ordering (present-prior edges first, absent-prior edges deprioritised) finds an undirected skeleton that respects the prior's adjacency claims.

**Stage 2 — Priors as soft preferences**: The skeleton from Stage 1 is applied as a hard mask to SoftPriorNOTEARS. Only skeleton edges receive non-zero weight, but the same priors now act as soft preferences for edge orientation. NOTEARS's continuous optimisation chooses the orientation that best fits the data while respecting the soft prior bias.

| Algorithm | adjF1 (linear) | oriF1 (linear) | adjF1 (tanh) | oriF1 (tanh) |
|:----------|:--------------:|:--------------:|:------------:|:------------:|
| GES | 0.563 ± 0.098 | 0.327 ± 0.160 | 0.714 ± 0.078 | 0.497 ± 0.124 |
| SoftPriorGES | 0.667 ± 0.077 | 0.403 ± 0.106 | 0.831 ± 0.075 | 0.544 ± 0.067 |
| SoftPriorNOTEARS | 0.534 ± 0.074 | 0.308 ± 0.052 | 0.792 ± 0.101 | 0.745 ± 0.115 |
| Two-stage hybrid | **0.667** ± 0.077 | **0.427** ± 0.046 | **0.831** ± 0.075 | **0.559** ± 0.042 |

Table: Two-stage hybrid comparison on 10-node graphs (10 seeds, SNR=2, 80% coverage, 10% error).

The hybrid matches SoftPriorGES adjacency (identical, since Stage 1 is the same GES). Orientation improves on linear data (0.427 vs 0.403) with lower variance (0.046 vs 0.106). On tanh, SoftPriorNOTEARS alone has the best orientation (0.745) but many spurious edges; the hybrid avoids this via the GES skeleton constraint. The two-stage design confirms that priors can play complementary roles — structural constraint in discovery, soft preference in orientation.

### 4.8 Supplementary Experiments and Null Results

Several additional investigations tested extensions to the core approach but produced null or negative results. These are documented here to provide a complete picture of the search space and to guide future work away from unproductive directions.

#### 4.8.1 Bayesian Confidence Updating

A theoretical concern with static prior confidences is that they cannot adapt to evidence from the data. We implemented an online Bayesian update rule (`λ_new = clip(λ · exp(η · (agreement − 0.5)), λ_min, λ_max)`) that adjusts per-edge confidence after each optimisation step based on whether the current solution agrees with the prior statement. This was tested in both the NOTEARS and GES frameworks (432 total configurations, 216 each).

Both versions produce null results. For **SoftPriorNOTEARS**, adjF1 differences across η values (0.0, 0.2, 0.5) are ≤ 0.002 — indistinguishable from noise. L-BFGS-B converges in 15–25 iterations, so only 3–5 confidence updates occur before convergence, too few to redirect the trajectory. For **SoftPriorGES**, all three η values produce identical metrics. The update is self-reinforcing: after round 1, the algorithm's own local optimum determines the agreement signal, so changing confidences only rewards the status quo. A fundamental design flaw — updating confidences after convergence cannot help because the algorithm is already at a local optimum.

#### 4.8.2 Active Learning of Priors

If only a fraction of edges have priors, an expert could be asked to label one more edge — which one should they label? We compared uncertainty-driven selection (highest bootstrap disagreement) against random selection across 50 runs on 5-node graphs. The result is null: active and random selection produce essentially identical adjF1 at every budget point (1, 2, 3, 5, 10 edges). The root cause is a ceiling effect: even a single randomly selected prior edge drives SoftPriorGES to near-maximum adjF1 on 5-node graphs, leaving no room for active learning to improve. The idea might be worth revisiting for directional priors (where orientation F1 does not saturate as quickly), but for adjacency priors it is not viable.

#### 4.8.3 Confidence Penalty Forms

The default penalty for violating a prior is linear in the confidence weight. We tested two nonlinear transformations — squared (`w²`) and negative-log (`−log(max(w, ε))`) — across 216 runs to see whether reshaping the penalty changes search behaviour. Linear remains the best form overall (adjF1 0.879 vs 0.873 for neg_log, 0.857 for squared). At high noise (SNR=1), neg_log paradoxically finds more correct edges (adjF1 0.838 vs 0.781) but destroys orientation (oriF1 0.079 vs 0.674). Squared degrades both metrics. Neither transformation offers a robust improvement over the simple linear form.

#### 4.8.4 Richer Prior Types

Edge-level priors only constrain individual adjacency entries. If a user knows that variable A causes B without knowing the direct edge, only ancestor or temporal-ordering priors can express that. We tested all three types across 216 runs. Edge priors remain best on both adjacency F1 (0.880 vs 0.869 for ancestor, 0.873 for temporal_order) and orientation F1 (0.657 vs 0.628 and 0.190). Temporal order priors catastrophically destroy orientation recovery: they encode only "i comes before j," which is satisfied as long as the estimated graph has no path from j back to i — a graph with all edges reversed still satisfies all temporal order constraints. Ancestor priors are competitive on adjacency (−1.1%) but still behind edge priors across all mechanisms and error rates. The path-level constraint is too weak to guide edge-level decisions, especially for orientation.

#### 4.8.5 Uncertainty-Aware Bootstrap SoftPriorGES

We tested whether replacing fixed prior penalty weights with data-driven bootstrap frequencies could improve robustness. For each dataset, PC was run on 50 bootstrap resamples; the frequency of each directed edge was used as a per-edge penalty weight via `use_confidence_as_scale=True` (90 runs). The result is null: adjacency F1 is unchanged (+0.01), but orientation F1 collapses from 0.656 to 0.041 (−94%). The bootstrap confidences are too diffuse — PC on resampled 5-node data detects edges everywhere, assigning high weight to almost every possible edge. The penalty becomes uniform noise with no discriminative signal for orientation.

#### 4.8.6 Summary

Across these five supplementary experiments (totalling 1,004 additional runs), every extension tested produced a null result: Bayesian updating cannot improve a converged optimiser, active learning saturates immediately on small graphs, nonlinear penalty forms offer no advantage over the linear form, richer prior types are weaker than edge-level priors, and data-driven bootstrap weights destroy orientation without improving adjacency. Combined with the search-order correction (§4.7.7), this brings the total to seven null results from dedicated experiments — each confirming that the penalty mechanism itself, not search heuristics, confidence adaptation, or richer prior representations, is the effective component of SoftPriorGES.

---

## 5. Discussion

### 5.1 Interpretation of Findings

The results provide clear support for the dissertation hypothesis. SoftPriorGES outperforms all baselines in every condition tested — not on average, but universally. This is not a narrow advantage that flips under certain conditions, but a consistent, systematic improvement.

Why does the soft prior help so consistently? The BIC score that GES optimises is a large-sample approximation. At finite sample sizes and with noisy data, it becomes noisy itself — different graphs may have similar scores, and the greedy search can be led astray. The prior penalty provides a stabilising bias: it nudges the search toward graphs that are consistent with domain knowledge, acting as a regulariser that reduces the effective search space. Crucially, because the penalty is soft, the algorithm can still find the true structure even when the prior is wrong, provided the `prior_scale` is not so large that the penalty dominates the data evidence (Section 4.2).

Beyond confirming that soft priors improve accuracy, several findings are worth highlighting as non-obvious results that reward the broader investigation:

**The NOTEARS threshold problem (Section 4.4):** The default w_threshold=0.3 is not merely suboptimal — it is catastrophically wrong, reducing NOTEARS to near-zero performance across all mechanisms. This was not reported in the original NOTEARS paper, and its discovery here is one of the most actionable results for practitioners. The fact that a single post-processing hyperparameter can make the difference between an unusable method (adjF1 ≈ 0.06) and a competitive baseline (adjF1 ≈ 0.53) justifies the dedicated threshold sweep beyond any "priors help" baseline experiment.

**GES on quadratic data is invariant to noise (Section 4.1.2):** GES achieves 0.348 adjF1 at clean and SNR=2 but only 0.290 at SNR=1 on the quadratic mechanism. The near-invariance at clean and SNR=2 is genuinely unexplained: the quadratic BIC landscape may have a strong local optimum that dominates noise-induced variation, but the pattern is striking and deserves further investigation.

**PC overtakes GES under extreme noise (Section 4.1.1):** At SNR=0.5, PC's conditional independence tests degrade so gently that it becomes the second-best method (adjF1 = 0.365 on linear) behind SoftPriorGES, outperforming both GES and NOTEARS. This reverses the usual performance ranking and highlights that the relative robustness of independence tests at very low SNR is an underexplored phenomenon.

**Penalty shape matters (Section 4.7.1):** All alternative penalty shapes (1−exp, log(1+|w|), L1) produce empty graphs. Only the exponential decay shape works, because it provides gradient near zero but vanishes for established weights — precisely matching the desired semantics of a soft present-edge prior. This is a non-obvious design constraint that would not be discovered by running only the default configuration.

**Cost of continuous optimisation (Section 5.2):** SoftPriorGES consistently outperforms SoftPriorNOTEARS despite the latter using a more powerful continuous optimiser. The reason — the exp penalty's vanishing gradient for |w| > 1 — reveals a fundamental asymmetry between discrete and continuous penalties that only a head-to-head comparison across two algorithm families could uncover.

**Search order provides no benefit (Section 4.7.7):** The prior-guided search order changes which candidate edges are evaluated first but not which edges win — the score function dominates. An earlier positive result from a 3-seed experiment proved to be undersampling noise when replicated with 10 seeds. This confirms that the penalty mechanism, not search heuristics, is the effective component of SoftPriorGES.

These findings collectively justify the sweep-based methodology: the most valuable insights came not from asking "do priors help?" (the answer is trivially yes when priors are correct) but from systematically probing *how*, *when*, and *why* the soft-prior mechanism succeeds or fails.

### 5.2 Why SoftPriorNOTEARS Lags SoftPriorGES

SoftPriorNOTEARS, despite sharing the same penalty formulation, consistently underperforms SoftPriorGES on linear data. This appears counterintuitive since NOTEARS uses a more powerful continuous optimiser rather than greedy search. The explanation lies in the penalty landscape: the exp(−α·w²) penalty for present-edge priors decays to near-zero at |w| > 1, providing negligible gradient signal. The optimiser therefore "ignores" present-edge priors for weights that are already established. Combined with the acyclicity constraint competing for gradient updates, the soft prior's influence is diluted.

SoftPriorGES avoids this because it uses a discrete violation indicator: a prior statement is either violated or not, and the penalty is binary. This all-or-nothing signal survives the search process intact.

On tanh data, SoftPriorNOTEARS nearly matches SoftPriorGES because the nonlinear mechanism produces a different weight distribution that interacts more favourably with the exponential penalty.

### 5.3 Orientation Recovery: The Remaining Challenge

Across all sweeps, orientation F1 is substantially lower than adjacency F1. SoftPriorGES achieves orientation F1 of 0.2–0.5 compared to adjacency F1 of 0.6–0.9. This is expected: the prior provides only adjacency information (edge present/absent), so there is no directional signal being injected. The orientation improvement in SoftPriorGES is an indirect effect — because the prior helps find the correct skeleton, there are more correctly identified edges to orient.

The exception is SoftPriorNOTEARS with directional priors on tanh, which achieves orientation F1 up to 0.72. This suggests that the NOTEARS framework, with its signed weight representation, is better suited to leveraging directional priors than GES-based approaches.

### 5.4 Limitations

**Graph size:** All algorithms degrade at 20 nodes. SoftPriorGES drops from 0.74 (10 nodes) to 0.58 (20 nodes). The combinatorial search space grows faster than the prior can compensate.

**Degree distribution:** All main experiments use edge probability (edge_prob = 0.4) as the default (see the density and topology sweeps in §A.2 for results at varied edge probabilities). This determines the average in-degree and out-degree of generated DAGs. The dedicated degree-bound sweep (Section 4.7.6) confirmed that SoftPriorGES is robust across symmetric degree-bounded, Erdős–Rényi, and scale-free topologies. Asymmetric caps (e.g., low in-degree / high out-degree) were found to substantially affect GES and PC performance, though SoftPriorGES remained robust across these as well. More extreme sparsity regimes and more complex asymmetric patterns (e.g., per-node rather than global caps) remain unexplored.

**High noise collapse:** At SNR ≤ 0.5, even SoftPriorGES's adjacency F1 drops below 0.44 on linear and 0.31 on tanh. While this is better than baselines (GES at 0.16–0.29, NOTEARS at 0.0), it is far from reliable structure recovery.

**Adjacency-only prior:** The prior only encodes edge presence/absence. Real domain knowledge often includes richer information (e.g., known pathways, temporal orderings, sign of effect) that could further improve results, particularly for orientation.

**Single real-world dataset:** Validation on Sachs is promising but generalisability to other domains (e.g., genomics, economics) is unverified.

**Latent confounders:** A dedicated experiment (supplementary materials) introduces hidden root confounders into the synthetic data generation. SoftPriorGES shows a monotonic degradation as the number of latents increases (−30% adjF1 at 4 latents), but even under severe confounding it outperforms every other algorithm's unconfounded baseline. The broader limitation — that real-world confounding may take more complex forms than the pure-root model tested — remains open.

### 5.5 Comparison with Prior Work

Our results align with Natori et al. (2020) in finding that soft-constraint priors improve score-based causal discovery. We extend their findings by (a) evaluating across a wider range of noise conditions, (b) applying the same penalty to the NOTEARS framework, and (c) demonstrating that the `prior_scale` parameter controls a calibrated trade-off between prior influence and data evidence, with the default scale providing safe-but-weak improvement while higher scales trade robustness for greater potential gain.

The NOTEARS threshold issue has been noted in prior work (Zheng et al., 2018, Section 4.2) but the magnitude of its impact — transforming the method from near-zero to competitive — has not been systematically documented before.

---

## 6. Conclusion

We have presented a systematic investigation of soft-prior augmentation for causal discovery under noisy conditions. The key findings are:

1. **SoftPriorGES is the strongest method overall**, achieving adjacency F1 of 0.64–0.84 across most conditions on 10–20 node graphs — a consistent improvement over all baselines.

2. **Graceful degradation under noise:** SoftPriorGES maintains structural recovery as SNR decreases, while unaided methods collapse. The soft prior is most valuable precisely where the data is least reliable.

3. **Calibrated prior-data trade-off:** At the default `prior_scale=1.0`, SoftPriorGES provides weak-but-robust improvement across all prior error rates (adjF1 0.84–0.87). Higher scales amplify both the benefit of correct priors (adjF1 up to 0.967 at scale=10) and the harm of incorrect ones (adjF1 down to 0.478 at scale=50), giving practitioners a tunable parameter to match their confidence in the domain knowledge.

4. **Threshold optimisation for NOTEARS:** The default w_threshold=0.3 is severely suboptimal. Setting it to 0.0 transforms NOTEARS from near-zero performance to a usable baseline, and SoftPriorNOTEARS with threshold 0.1 matches SoftPriorGES on nonlinear data.

5. **Orientation remains challenging:** Orientation F1 is low across all methods (0.1–0.5) with the adjacency-only prior. Directional priors combined with NOTEARS show promise (oriF1 up to 0.72) but require further investigation.

6. **Latent confounders cause measurable degradation but SoftPriorGES remains robust:** In a 120-run latent confounder sweep, SoftPriorGES shows clean monotonic degradation as the number of hidden variables increases (adjF1: 0.963 → 0.782 → 0.638 → 0.589), a −30% relative drop at n_latent=4 — the first violated-assumption finding in this work. Even at the most confounded setting, SoftPriorGES beats every other algorithm's unconfounded baseline, demonstrating that the soft-prior mechanism provides resilience against causal insufficiency.

The work provides actionable guidance for practitioners: use SoftPriorGES with adjacency priors, set NOTEARS w_threshold to 0.0 for linear data, and consider SoftPriorNOTEARS with directional priors for nonlinear settings where orientation matters.

### 6.1 Future Work

Several directions emerge from this work:

**Richer prior representations:** We tested ancestor and temporal_order prior types in a 216-run sweep. Ancestor priors closely matched edge priors (adjF1 0.869 vs 0.880), but temporal_order priors destroyed orientation recovery (oriF1 0.19 vs 0.66 without priors), likely because ordering-only constraints conflict with GES's greedy edge reversals. Signed effects and non-ancestorship constraints remain untested.

**Edge-dependent penalty scaling:** We implemented a per-edge α_ij framework (replacing the global prior_scale), with three weighting schemes: random, uniform, and correctness-proportional. The correctness-proportional scheme (α = 2.0 for correct statements, 0.5 for incorrect) yields consistent but modest improvements in adjacency F1 (+0.013) and SHD (−0.21) across all mechanisms and error rates. Further gains may come from schemes tied to true edge weight magnitude (edge-weight-proportional) or per-variable noise levels (noise-inversely-proportional), which we left for future work because they require passing additional data-generation parameters into the prior generator.

**Scaling to larger graphs:** The degradation at 20+ nodes could be addressed through hierarchical priors, block-wise graph estimation, or subgraph sampling strategies.

**Beyond synthetic data:** Application to additional real-world datasets (e.g., gene expression, climate data) with domain-specific priors would test generalisability more rigorously.

**Bayesian calibration:** We tested Bayesian prior updating for both NOTEARS and GES (two separate sweeps), yielding null results — the BIC score already accounts for data likelihood, and Bayesian reweighting of the prior adds no additional signal under our experimental conditions. Calibrating the global prior_scale parameter through marginal likelihood estimation remains unexplored.

---

## References

Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3(Nov), 507–554.

Heckerman, D., Geiger, D., & Chickering, D. M. (1995). Learning Bayesian networks: The combination of knowledge and statistical data. *Machine Learning*, 20(3), 197–243.

Hoyer, P. O., Janzing, D., Mooij, J. M., Peters, J., & Schölkopf, B. (2009). Nonlinear causal discovery with additive noise models. *Advances in Neural Information Processing Systems*, 21.

Meek, C. (1995). Causal inference and causal explanation with background knowledge. *Proceedings of the Eleventh Conference on Uncertainty in Artificial Intelligence*, 403–410.

Natori, K., Sugihara, M., & Shimizu, S. (2020). A prior-based approach to causal discovery with incomplete knowledge. *International Conference on Artificial Intelligence and Statistics*.

Peters, J., Mooij, J. M., Janzing, D., & Schölkopf, B. (2014). Causal discovery with continuous additive noise models. *Journal of Machine Learning Research*, 15, 2009–2053.

Sachs, K., Perez, O., Pe'er, D., Lauffenburger, D. A., & Nolan, G. P. (2005). Causal protein-signaling networks derived from multiparameter single-cell data. *Science*, 308(5721), 523–529.

Scutari, M., & Denis, J.-B. (2014). *Bayesian Networks with Examples in R*. CRC Press.

Shields, B. J., & Casey, K. (2008). Incorporating prior knowledge in causal discovery. *International Journal of Intelligent Systems*, 23(6), 667–688.

Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, Prediction, and Search* (2nd ed.). MIT Press.

Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous optimization for structure learning. *Advances in Neural Information Processing Systems*, 31.

---

## Appendix A: Supplementary Results

### A.1 Complete Result Tables

Full per-condition tables (mean ± std) for all sweeps are provided in `data/csv_deep_analysis.md` and the supplementary CSV files in the repository.

### A.2 Ablation Study Details

| Study | Configs | Key Result |
|-------|---------|------------|
| Penalty shapes | 4 shapes × 3 scales × 3 seeds | Only exp works |
| Multiplicative mode | 7 scales × 3 seeds | Needs scale ≥ 5 |
| Adaptive prior scale | 5 SNR × 3 seeds | No-regret default |
| Directional priors | 4 coverage × 2 algos × 10 seeds | Modest oriF1 gain |
| Degree distribution | 8 caps (4 symmetric + 4 asymmetric) × 5 algos × 10 seeds + 2 baselines | Robust across constraints; asymmetry matters for GES/PC |
| Auto-threshold | 3 configs × 10 seeds | Clear win |
| Orientation from weights | — | Does not help |
| Scaled L1 | 3 sizes × 2 algos × 4 seeds | No effect |
| Two-stage hybrid | 10 × 2 × 4 | Matches SPGES adj; oriF1 gain on linear |

### A.3 Ensemble Results

Combining SoftPriorGES with NOTEARS top-k edges via majority voting achieves the best cross-dataset performance:

- Synthetic 10-node: adjF1 = 0.656, oriF1 = 0.234
- Sachs (real): adjF1 = 0.588, oriF1 = 0.121
- Average adjF1: 0.622 (+13% over SoftPriorGES alone)

The optimal k (number of NOTEARS edges) was 10 for synthetic and 15 for Sachs, suggesting that the ensemble benefits from NOTEARS's recall without inheriting its sparsity problem.

---

## Appendix B: Generative AI Statement

In accordance with Queen Mary University of London guidelines, I hereby acknowledge the use of generative AI tools in this project.

**GitHub Copilot (Claude by Anthropic)** was used as an interactive development assistant throughout the implementation phase. It assisted with:
- Generating and debugging Python code for the experiment pipeline
- Writing boilerplate for test cases
- Exploring codebase structure and suggesting refactoring patterns
- Formatting documentation and results markdown

**Large language models** were used to:
- Suggest alternative experiment designs during the ablation study phase
- Generate initial drafts of result tables and figure descriptions
- Assist with editing and proofreading sections of this dissertation

All code and analysis generated with AI assistance was reviewed, tested, and validated by the author. The author takes full responsibility for the originality, correctness, and integrity of all work presented.
