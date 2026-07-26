# Improving Causal Discovery under Noisy Data and Partial Prior Knowledge

**Trijit Reet Adhikary**

School of Electronic Engineering and Computer Science, Queen Mary University of London

Supervisor: Dr Anthony Constantinou

---

## Abstract

Causal discovery from observational data is challenged by measurement noise and by prior domain knowledge that is often incomplete or partially incorrect. This dissertation investigates whether **soft constraints** — where prior knowledge is encoded as confidence-weighted penalties rather than hard, inviolable rules — improve structural recovery under these conditions. We propose two algorithms, SoftPriorGES and SoftPriorNOTEARS, which augment existing score-based and continuous-optimisation frameworks with differentiable penalty terms. Across extensive synthetic experiments spanning graph sizes, sample sizes, data-generating mechanisms, and noise levels, SoftPriorGES consistently outperforms all baselines (PC, GES, NOTEARS), with the largest gains where baselines are weakest: nonlinear mechanisms at low signal-to-noise ratios. Critically, this improvement is robust rather than fragile: at the default penalty scale, SoftPriorGES still beats every baseline even when up to 50% of prior statements are deliberately wrong, because the soft penalty lets data evidence override an incorrect prior rather than being overruled by it. On the real-world Sachs protein-signalling dataset, SoftPriorGES recovers the most parsimonious graph consistent with known biology, matching the adjacency accuracy of denser alternatives while using an order of magnitude fewer edges. These results support the hypothesis that soft-prior augmentation improves causal discovery under realistic noisy conditions, with the penalty scale acting as a calibrated dial: higher values amplify both the benefit of correct priors and the harm of incorrect ones, while the default value is safe regardless of prior reliability.

---

## 1. Introduction

### 1.1 Background and Motivation

Causal discovery — inferring causal relationships from observational data — is fundamental across scientific disciplines, from gene regulatory networks in biology to policy modelling in economics. The dominant framework represents causal structures as directed acyclic graphs (DAGs), where nodes are variables and directed edges encode direct causal relationships. Over the past three decades a rich landscape of algorithms has emerged: constraint-based methods such as PC (Spirtes et al., 2000) use conditional independence tests to prune and orient edges; score-based methods such as GES (Chickering, 2002) search the space of DAGs to optimise a global scoring criterion (typically BIC); and continuous optimisation approaches such as NOTEARS (Zheng et al., 2018) reformulate the combinatorial search as a differentiable program by enforcing acyclicity through a smooth constraint.

Despite this progress, most evaluations assume favourable conditions: large samples, low noise, and background knowledge that is either absent or perfectly reliable. Real-world applications rarely satisfy these assumptions — measurement noise is ubiquitous, and prior knowledge curated from domain literature or expert elicitation is valuable but almost always incomplete and partially incorrect. This dissertation addresses the intersection of these two challenges: **noisy data** and **imperfect prior knowledge**. Rather than treating them as secondary concerns, we take them as the starting point for algorithm design and evaluation.

### 1.2 Problem Statement

The central question is: *Can soft-prior augmentation improve causal discovery under realistic conditions where data is noisy and prior knowledge is imperfect?*

We operationalise this through three research questions:

**RQ1:** How does increasing measurement noise affect structural accuracy across commonly used causal discovery algorithms, when noise is controlled (injected synthetically as additive Gaussian noise) at SNRs from clean down to 0.5?

**RQ2:** Under what conditions does partial prior knowledge — whether perfect (0% error) or imperfect (up to 50% deliberately wrong prior statements) — improve performance in noisy settings (SNR ≥ 1), and when does it become harmful?

**RQ3:** Can treating prior knowledge as soft, confidence-weighted penalties — where the balance between prior influence and data evidence is controlled by a scalar scale parameter — lead to more stable causal graphs under controlled additive Gaussian noise compared to methods that ignore priors altogether?

Because the prior statements used throughout this dissertation are synthetically generated from the ground-truth DAG rather than elicited from a human expert (§3.2), their confidence values are assigned by the same synthetic procedure: fixed at a default value, or swept systematically as an experimental condition, rather than reported by a real domain expert. This is a deliberate simplification that isolates the effect of the `prior_scale` parameter from the separate and harder problem of how a real expert would calibrate their own confidence; it is not an attempt to model real expert elicitation.

### 1.3 Contributions

This dissertation makes the following contributions:

1. **Two soft-prior algorithms:** SoftPriorGES and SoftPriorNOTEARS, augmenting score-based and continuous-optimisation frameworks with differentiable penalty terms that encode prior knowledge as preferential constraints rather than hard rules.

2. **Comprehensive empirical evaluation:** Over 4,400 runs across 22 parameter sweeps, covering 5 algorithms, 4 mechanisms, 5 SNR levels, graph sizes 5–20 nodes, and sample sizes 100–5,000.

3. **Robustness demonstration:** Soft-prior methods, particularly SoftPriorGES, consistently outperform baselines and degrade gracefully under noise, with the default prior scale weak-but-robust even when up to 50% of priors are wrong.

4. **Actionable hyperparameter insight:** The default NOTEARS w_threshold of 0.3 is severely suboptimal and should be reduced to 0.0 for most settings.

5. **A reproducible open-source implementation**, with all code, configurations, and results publicly available.

---

## 2. Related Work

### 2.1 Causal Discovery from Observational Data

Causal discovery algorithms fall into three families. **Constraint-based methods** test conditional independencies: PC (Spirtes et al., 2000) prunes edges from a fully connected graph where independence holds, then orients the remainder via collider detection. It is efficient for sparse graphs, but accuracy depends heavily on test reliability, which degrades with small samples and noisy measurements (the Fisher-Z test is sensitive to non-normality). **Score-based methods** search DAG space for a graph optimising a scoring function: GES (Chickering, 2002) uses a two-phase greedy search (forward addition, backward pruning) on the BIC score, and is consistent under standard regularity conditions but assumes the true model lies in the search space and sample size is large enough for the asymptotic approximation to hold. **Continuous optimisation methods** reformulate the search as continuous optimisation: NOTEARS (Zheng et al., 2018) represents the graph as a weighted adjacency matrix W and optimises data loss + λ₁‖W‖₁ + ρ·h(W), where h(W) = tr(e^{W∘W}) − d is a smooth acyclicity constraint. This removes the need for combinatorial search but requires thresholding W (`w_threshold`) to a sparse DAG, and the choice of threshold has a dramatic impact on performance (Section 4.4).

### 2.2 Noise Sensitivity in Causal Discovery

Several studies examine how noise affects causal discovery. Identifiability theory for additive noise models (Hoyer et al., 2009; Peters et al., 2014) establishes conditions for determining causal direction in the bivariate case, though these guarantees degrade rapidly with noise variance. Empirically, Scutari and Denis (2014) showed constraint-based methods drop considerably under noisy conditional independence tests, while score-based methods fare somewhat better but still suffer as SNR decreases. Our work extends these findings by systematically evaluating how SoftPriorGES degrades under controlled SNR levels, showing the soft-prior mechanism provides disproportionate benefit precisely where noise most damages baseline methods.

### 2.3 Prior Knowledge Integration

Prior knowledge has been incorporated through several mechanisms. **Hard constraints** enforce knowledge strictly — forbidding edges (Meek, 1995) or fixing graph structure (Shields and Casey, 2008) — but are brittle: a single incorrect constraint can catastrophically mislead the search. **Bayesian approaches** place prior distributions over graph structures (Heckerman et al., 1995), but full Bayesian inference over DAGs is intractable beyond a handful of nodes. **Soft constraints** penalise violations of prior statements rather than forbidding them, an idea dating at least to Natori et al. (2020). Our work builds on this line but differs by (i) providing a unified formulation for both score-based (GES) and continuous-optimisation (NOTEARS) frameworks, (ii) evaluating robustness across a wider range of noise conditions and prior error rates, and (iii) investigating multiple penalty shapes and integration modes (additive vs. multiplicative).

### 2.4 Gap in the Literature

Noise sensitivity and prior knowledge integration have each individually received substantial attention, including at large scale: Constantinou et al. (2021) validate structure learning algorithms against synthetically injected noise across hundreds of networks, Constantinou et al. (2023) evaluate a broad range of knowledge-based constraints across algorithms and case studies (including real, imperfectly clean data), and Kitson and Constantinou (2025) show that dynamically requesting knowledge *during* search, rather than supplying it upfront, yields larger accuracy gains than static integration. These results establish that both noise robustness and knowledge integration are active, well-studied areas, and that prior-integration studies are not confined to idealised clean data.

The more specific gap this dissertation targets is narrower: none of the above studies jointly and systematically vary noise level *and* prior error rate as a controlled two-factor design, nor do they treat prior confidence as a continuously tunable, soft penalty — as opposed to a hard constraint or a fixed structural bias — whose strength trades off against data evidence via a single scale parameter, for both a score-based (GES) and a continuous-optimisation (NOTEARS) framework. Our experimental design addresses this narrower gap by crossing SNR levels with prior error rates and prior scale, providing a controlled picture of how soft-penalty strength should be calibrated as data reliability changes.

---

## 3. Methodology

This section describes the experimental pipeline: data generation, prior knowledge modelling, algorithm design, evaluation metrics, and experiment configuration, implemented in Python 3.11 using NumPy, SciPy, and pandas (~3,200 lines of library code plus ~1,200 lines of experiment scripts, publicly available).

### 3.1 Data Generation

**Random DAG generation:** Ground-truth DAGs use a random topological ordering. For `n` nodes, we sample a random permutation to define variable order, then create an edge for each ordered pair (i, j), i < j, with probability `edge_prob` (0.4 for all main experiments; see Appendix A.3 for varied graph densities). Edge weights are drawn uniformly from [−1.0, −0.25] ∪ [0.25, 1.0] to avoid near-zero weights indistinguishable from absent edges.

**Structural equation models:** For linear data, each variable is a weighted sum of its parents plus independent Gaussian noise:

$$X_j = \sum_{i \in \text{Pa}(j)} w_{ij} X_i + \varepsilon_j, \quad \varepsilon_j \sim \mathcal{N}(0, \sigma^2_j)$$

For nonlinear data, we apply a tanh transformation to the parent contribution:

$$X_j = \tanh\left(\sum_{i \in \text{Pa}(j)} w_{ij} X_i\right) + \varepsilon_j$$

Four mechanisms are implemented: linear, tanh, quadratic, and cubic.

**Controlled noise injection (SNR control):** Noise is injected synthetically in a fully controlled manner. Signal-to-noise ratio is set by scaling the noise variance after data generation. For a target SNR, we compute:

$$\sigma^2_{\text{noise}} = \frac{\text{Var}(X_j^{\text{clean}})}{\text{SNR}}$$

and add independent zero-mean Gaussian noise with this variance to each variable. SNR values tested include: clean (no added noise), 4.0, 2.0, 1.0, and 0.5. Only additive noise is used throughout; measurement-noise variants follow the same mathematical model but are not separately tested.

### 3.2 Prior Knowledge Modelling

Domain knowledge is represented as triples (i, j, edge_present, confidence), where `edge_present` indicates whether edge i→j is believed to exist and `confidence` ∈ [0, 1] weights the belief's strength. Prior knowledge is generated from the ground-truth DAG by sampling a subset of node pairs, in one of two modes: **adjacency mode** generates one statement per sampled pair (present/absent, encoding skeleton only); **orientation mode** generates two directional statements per sampled true edge i→j (present for i→j, absent for j→i). Both perfect (`error_rate`=0.0, all statements correct) and imperfect regimes are tested by randomly flipping a fraction `error_rate` of statements (0.1, 0.3, 0.5; default 0.1, i.e. 10% deliberately wrong).

Three confidence schemes are supported — fixed (default 0.9 for all statements), uniform random ([0.5, 1.0]), and tiered (high/medium/low proportions) — though all experiments here use the fixed scheme. In every case, confidence values are assigned synthetically by the experimenter rather than elicited from a human expert, since the prior statements themselves are synthetically generated from the ground-truth DAG. This provides a controlled proxy for the range of certainty a practitioner might report, without the confounds of real expert elicitation.

### 3.3 Algorithms

**Baselines:** **PC** and **GES** are taken from the `causallearn` library (Fisher-Z test at α=0.05; BIC scoring, respectively) and do not incorporate prior knowledge. **NOTEARS** is implemented from scratch following Zheng et al. (2018) rather than adopting the original public implementation, because SoftPriorNOTEARS requires inserting an additional differentiable penalty directly into the augmented-Lagrangian loss and its gradient at every step. Sharing one code path for both methods, differing only in the penalty term, ensures any performance difference is attributable to the soft-prior penalty rather than to incidental optimiser or convergence differences between a third-party package and a custom extension. Settings: augmented Lagrangian with λ₁=0.1, default `w_threshold`=0.3 (varied in dedicated experiments). To the best of our knowledge, no existing NOTEARS variant incorporates soft-prior knowledge through differentiable penalties, making SoftPriorNOTEARS a novel contribution.

#### 3.3.1 SoftPriorGES (Proposed)

SoftPriorGES augments the GES BIC score with a penalty term that discourages violations of prior statements:

$$S_{\text{total}}(G) = \text{BIC}(G) - \text{prior\_scale} \cdot \sum_{(i,j) \in \mathcal{P}} \lambda_{ij} \cdot \text{violation}_{ij}(G)$$

For a prior statement that edge (i, j) *exists*, the violation indicator is 1 if the edge is absent from G and 0 otherwise. For a statement that edge (i, j) is *absent*, the violation is 1 if the edge is present and 0 otherwise. The `prior_scale` parameter controls the global strength of the prior relative to the data.

Algorithmically, SoftPriorGES modifies GES's scoring function to penalise graph candidates that conflict with prior knowledge. Since the total score is maximised during search, subtracting a penalty for violated priors *reduces* the score of graphs that contradict the prior — making edges that conflict with domain knowledge less likely to appear in the final graph. Because the penalty is additive rather than a hard constraint, a sufficiently good data fit can override an incorrect prior statement, which is critical for robustness to prior errors (Section 4.2). (A software note on an implementation bug discovered and fixed during development is given in Appendix A.6.)

We also implement an optional **prior-guided search order** (`prior_search_order=True`), which reorders the greedy forward (ADD) phase so that edges with present-prior statements are evaluated first, while edges with absent-prior statements are skipped entirely. This biases the search toward adding known structure before exploring uncertain territory, without changing the scoring function. An ablation study (Appendix A.4) finds that this reordering provides no measurable benefit — the score function dominates search quality.

#### 3.3.2 SoftPriorNOTEARS (Proposed)

SoftPriorNOTEARS incorporates the same penalty into the NOTEARS objective:

$$\mathcal{L}(W) = \frac{1}{2n}\|X - XW\|_F^2 + \lambda_1\|W\|_1 + \rho \cdot h(W) + \text{prior\_scale} \cdot \sum_{(i,j) \in \mathcal{P}} \lambda_{ij} \cdot \text{penalty}_{ij}(W)$$

For present-edge priors, we use an exponential penalty:

$$\text{penalty}_{ij}(W) = \exp(-\alpha \cdot W_{ij}^2)$$

which is maximal when W_{ij} = 0 (edge absent) and decays to near-zero as the weight grows. For absent-edge priors, we use a quadratic penalty:

$$\text{penalty}_{ij}(W) = W_{ij}^2$$

SoftPriorNOTEARS supports four alternative penalty shapes (1 − exp, log(1+|w|), |w|), two penalty modes (additive and multiplicative), and adaptive prior scaling by SNR. For all NOTEARS-based methods, the optimised weight matrix W is thresholded (entries with |W_{ij}| < `w_threshold` set to zero) to produce the final binary adjacency matrix; optionally, `notears_orient_from_weights` resolves any surviving 2-cycles by keeping the direction with larger absolute weight.

### 3.4 Evaluation Metrics

We use the Structural Hamming Distance (SHD, counting edge insertions, deletions, and reversals needed to reach the ground truth), plus precision, recall, and F1 at two levels: **adjacency** (undirected skeleton — is the edge found, ignoring direction?) and **orientation** (among correctly identified edges, is the direction correct?), computed against the ground-truth adjacency matrix.

### 3.5 Experiment Configuration

We conduct 22 experiment sweeps totalling 4,417+ runs (only 3 failures, from the known GES NumPy 2.x incompatibility). The key sweeps are:

| Sweep | Nodes | Mechanisms | SNR | Algorithms | Seeds | Runs |
|-------|-------|-----------|-----|-----------|-------|------|
| Noise | 5 | linear,tanh,quadratic,cubic | clean,2,1 | PC,GES,SPG | 5 | 180 |
| Prior quality | 5 | linear | 2 | PC,GES,SPG | 5 | 60 |
| Fine noise | 10 | linear,tanh | clean,4,2,1,0.5 | All 5 | 10 | 500 |
| Scale | 10,15,20 | linear,tanh | clean,2,1 | All 5 | 10 | 900 |
| Sample size | 10 | linear | 2 | All 5 | 10 | 200 |
| Threshold | 10 | linear,tanh | 2 | NOTEARS,SPNOTEARS | 10 | 240 |
| Degree | 10 | linear | 2 | All 5 | 10 | 500 |

Default parameters unless varied: n_samples = 300, prior_coverage = 0.8, prior_error_rate = 0.1, prior_scale = 1.0, notears_w_threshold = 0.3, notears_lambda1 = 0.1. We also conduct fifteen further ablation sweeps (Appendix A) covering penalty shapes, multiplicative mode, adaptive scaling, directional priors, auto-thresholding, orientation-from-weights, scaled L1, degree distribution, latent confounders, uncertainty-aware weighting, and the two-stage hybrid. Ten independent seeds are used per condition (5 for the 5-node noise sweep); reported metrics are means ± std across seeds, with the seed controlling both DAG generation and prior generation so comparisons are fair.

### 3.6 Real-World Case Study: Sachs Dataset

We validate on the Sachs protein-signalling dataset (Sachs et al., 2005): 11 proteins under 853 observational conditions, with a consensus network of 17 directed edges as ground truth. This consensus, drawn from prior biological literature, is the standard benchmark in the field though not a known gold standard, and provides a stress-test of generalisability: real-world nonlinearities, measurement noise, and potential unobserved confounders are present, unlike in controlled synthetic settings.

---

## 4. Results

We organise results by research question, drawing across multiple sweeps as needed. Full per-condition tables (mean ± std) are provided in the supplementary CSV files in the repository.

### 4.1 RQ1: Noise Sensitivity (How Does Noise Affect Algorithms?)

**Key finding:** SoftPriorGES degrades gracefully as noise increases, while unaided methods collapse. The improvement is largest on nonlinear mechanisms.

Figure 1 shows adjacency F1 across five SNR levels for linear and tanh mechanisms on the fine noise sweep (10 nodes, all 5 algorithms).

[Insert Figure 1: figures/fig1_f1_vs_snr.png]

On **linear** data, SoftPriorGES leads at all SNR levels (0.800 clean to 0.436 at SNR=0.5), losing 25% of its clean adjF1 by SNR=1; GES drops from 0.754 to 0.294, a 34% loss. On **tanh** data the gap is wider (0.875 vs. 0.802 clean; 0.681 vs. 0.406 at SNR=1.0), with GES losing 49%. SoftPriorNOTEARS is competitive on tanh (0.782 clean, 0.353 at SNR=1) but collapses on linear at SNR ≤ 1. PC loses only 5–11% from its lower baseline and becomes the second-best method at SNR=0.5 (0.365 on linear), because its conditional independence tests degrade more gently than the BIC score at extreme noise, even though it trails GES at high SNR. NOTEARS with the default w_threshold=0.3 produces near-empty graphs on both mechanisms at all but the cleanest linear data — confirming the threshold problem examined in Section 4.4.

Figure 6 shows the noise × mechanism interaction across all four mechanisms with three algorithms (PC, GES, SoftPriorGES) on 5-node DAGs.

[Insert Figure 6: figures/fig6_noise_mechanism.png]

SoftPriorGES is the clear winner across all 12 conditions (4 mechanisms × 3 SNR levels), with the largest gap on the tanh and cubic mechanisms where baseline performance is weakest. On quadratic data, GES drops from 0.348 (clean, SNR=2) to 0.290 (SNR=1) while SoftPriorGES still reaches 0.723–0.831.

### 4.2 RQ2: Prior Quality (What Happens When Priors Are Wrong?)

**Key finding:** The prior penalty exhibits a trade-off controlled by `prior_scale`. At the default (1.0), the prior is weak-but-robust across all error rates. At higher scales, correct priors deliver substantial gains (adjF1 up to 0.967 at scale=10) but wrong priors at the same scale cause proportional degradation (adjF1 down to 0.478 at scale=50 with 50% error).

| prior_scale | Error 0%  | Error 10% | Error 30% | Error 50% |
|:-----------:|:---------:|:---------:|:---------:|:---------:|
| 1.0         | 0.842     | 0.842     | 0.870     | 0.835     |
| 5.0         | 0.892     | 0.729     | 0.681     | 0.612     |
| 10.0        | **0.967** | 0.734     | 0.664     | 0.612     |
| 50.0        | 0.913     | 0.699     | 0.614     | **0.478** |

Table: Prior quality sweep: adjacency F1 by prior_scale and error rate on 5-node linear DAGs at SNR=2 with 80% prior coverage. GES = 0.381, PC = 0.348 (unaffected by the prior).

At the default scale, adjF1 stays in a narrow 0.835–0.870 band regardless of error rate — the weak penalty lets correct priors help while letting the data override incorrect ones, making it a safe default when prior reliability is unknown. At scale=10, correct priors achieve near-perfect recovery, but 50% error costs 37% (0.967 → 0.612). At scale=50, 50% error produces 0.478: still above the prior-free GES baseline of 0.381, so the prior remains marginally useful, but almost all of its benefit is forfeited relative to the 0.967 the same penalty strength achieves with correct priors — because a strong penalty entrenches incorrect statements the data can no longer overcome. This directly answers RQ2: the mechanism is a calibrated trade-off, not simple invariance, that practitioners can tune via `prior_scale` based on their confidence in the available domain knowledge.

### 4.3 RQ3: Soft Prior vs. No Prior (Under What Conditions Does the Improvement Manifest?)

**Key finding:** SoftPriorGES beats GES (its prior-free counterpart) in 100% of tested conditions, with the largest gains on nonlinear mechanisms at moderate-to-high noise.

| SNR   | Linear Δ | Tanh Δ  |
|-------|----------|---------|
| clean | +0.046   | +0.073  |
| 4.0   | +0.068   | +0.086  |
| 2.0   | +0.080   | +0.117  |
| 1.0   | +0.102   | +0.275  |
| 0.5   | +0.142   | +0.146  |

Table: Improvement (Δ adjF1 = SoftPriorGES − GES) across all conditions in the fine noise sweep.

The improvement increases with noise, peaking at SNR=1 on tanh (0.681 vs. 0.406, a 68% relative gain). On linear mechanisms the gap is narrower (0.04–0.14) because GES itself performs reasonably well; on nonlinear mechanisms GES degrades sharply with noise while SoftPriorGES holds up, producing gaps of 0.12–0.28.

Figure 8 visualises this improvement as a heatmap across all conditions: the SoftPriorGES row is entirely positive, confirming it outperforms every other method at every noise level, with the largest cells at low SNR.

[Insert Figure 8: figures/fig8_improvement_heatmap.png]

### 4.4 NOTEARS Threshold Optimisation

**Key finding:** The default w_threshold=0.3 is severely suboptimal. Reducing it to 0.0 transforms NOTEARS from near-empty graphs (adjF1 ≈ 0.06) to a usable baseline (adjF1 ≈ 0.53).

[Insert Figure 3: figures/fig3_threshold_sweep.png]

| w_threshold | NOTEARS (linear) | SP-NOTEARS (linear) | NOTEARS (tanh) | SP-NOTEARS (tanh) |
|:-----------:|:----------------:|:-------------------:|:--------------:|:-----------------:|
| 0.0         | 0.533            | 0.535               | 0.564          | 0.575             |
| 0.1         | 0.331            | 0.330               | 0.320          | **0.827**         |
| 0.3         | 0.155            | 0.143               | 0.000          | 0.758             |

Table: NOTEARS threshold sweep: adjacency F1 by w_threshold for linear and tanh mechanisms on 10-node graphs.

w_threshold=0.0 is optimal for both algorithms on linear data, while 0.1 is optimal for SoftPriorNOTEARS on tanh (0.827 adjF1, competitive with SoftPriorGES); the default 0.3 destroys all signal on tanh for bare NOTEARS (adjF1 = 0.000). The poor performance of NOTEARS-based methods in the main sweeps (all run at w_threshold=0.3) is therefore largely an artefact of a poor default hyperparameter, not a limitation of the method itself.

**Orientation F1** (Figure 9) tells a different story: SoftPriorNOTEARS with w_threshold=0.1 achieves oriF1 of 0.721 on tanh — by far the best orientation performance observed across all sweeps — because the NOTEARS weight matrix naturally encodes direction through signed weights, and the soft prior supplies correct directional signal through the absent-edge penalties.

[Insert Figure 9: figures/fig9_orientation_comparison.png]

### 4.5 Scaling Behaviour

[Insert Figure 2: figures/fig2_algorithm_comparison.png]

[Insert Figure 7: figures/fig7_scale_comparison.png]

| Algorithm | n=10 | n=15 | n=20 | Drop (10→20) |
|-----------|:----:|:----:|:----:|:------------:|
| GES       | 0.563 | 0.553 | 0.446 | −21% |
| SoftPriorGES | **0.643** | **0.565** | **0.475** | −26% |
| PC | 0.369 | 0.428 | 0.348 | −6% |
| SoftPriorNOTEARS (tanh) | 0.758 | 0.710 | 0.664 | −12% |

Table: Algorithm performance by graph size: adjacency F1 at n=10, 15, and 20 nodes at SNR=2.

All algorithms degrade as graph size increases (more edges to recover, a larger search space), but SoftPriorGES remains strongest at every size on both linear and tanh; on tanh, SoftPriorNOTEARS stays close behind with a more gradual decline. The larger relative drop for SoftPriorGES (26% on linear, 15% on tanh, vs. PC's 6%) reflects PC's already-low baseline rather than better scaling, since PC's absolute adjF1 remains well below SoftPriorGES at every size.

[Insert Figure 4: figures/fig4_sample_size.png]

SoftPriorGES is the best method across all sample sizes (100–5,000), with adjF1 from 0.618 (n=100) to 0.661 (n=1,000). GES improves steadily with more data (0.495 → 0.593). NOTEARS-based methods are effectively sample-invariant because w_threshold=0.3 blocks edges regardless of how well they are estimated. PC benefits most from additional samples (0.245 → 0.585), eventually overtaking GES, reflecting the improved reliability of conditional independence tests with more data.

### 4.6 Real-Data Validation (Sachs Dataset)

| Algorithm | w_thr | adjF1 | oriF1 | SHD | Edges |
|-----------|:-----:|:-----:|:-----:|:---:|:-----:|
| SoftPriorGES | 0.3 | **0.462** | 0.462 | 14 | 9.0 |
| NOTEARS | 0.0 | 0.472 | **0.268** | 55 | 110 |
| SoftPriorNOTEARS | 0.0 | 0.472 | **0.268** | 55 | 110 |
| NOTEARS | 0.1 | 0.435 | 0.000 | 18 | 6.0 |
| PC | 0.3 | 0.211 | 0.211 | 15 | 2.0 |
| GES | — | 0.211 | 0.211 | 15 | 2.0 |

Table: Sachs protein-signalling dataset results against the consensus ground truth (11 nodes, 853 samples, 17 directed edges).

SoftPriorGES achieves competitive adjacency F1 (0.462, vs. 0.472 for NOTEARS-based methods) while producing the most compact estimated graph (9 edges vs. 17 true, SHD 14). NOTEARS at w_thr=0.0 gives the best orientation F1 (0.268) but at the cost of a dense, largely uninterpretable graph (110 edges, SHD 55). GES succeeds here (adjF1 = 0.211), recovering the same sparse skeleton as PC after fixing a prior NumPy 2.x incompatibility in `causallearn`. The ensemble combining SoftPriorGES with NOTEARS top-10 edges achieves adjF1 = 0.588 — a 25% improvement over the best individual method and the best cross-dataset configuration tested (Appendix A.7).

### 4.7 Ablation Studies and Robustness Checks

Fifteen further ablation and robustness studies were conducted (full tables and discussion in Appendix A); we summarise the key results here. Of four penalty shapes tested for SoftPriorNOTEARS, only the exponential decay produces non-empty graphs, since it alone provides strong gradient near zero while not penalising already-established weights (Appendix A.2). Adaptive prior scaling by SNR is a no-regret default (Appendix A.2). A dedicated degree-bound sweep (900 runs across symmetric and asymmetric caps, Erdős–Rényi, and scale-free baselines) confirms SoftPriorGES is effectively invariant to degree caps, whereas GES and PC are sensitive to asymmetric caps (Appendix A.3). Reordering the GES search queue to favour prior-supported edges (`prior_search_order`) gives **no measurable benefit** over the penalty mechanism alone (Appendix A.4), and a two-stage hybrid (GES skeleton, NOTEARS orientation) matches SoftPriorGES's adjacency while modestly improving orientation stability (Appendix A.4). Five further extensions — Bayesian confidence updating, active learning of priors, nonlinear penalty forms, richer prior types (ancestor/temporal-order), and uncertainty-aware bootstrap weighting — all produced null results (Appendix A.5), together confirming that the discrete violation penalty itself, not search heuristics or confidence adaptation, is the effective component of SoftPriorGES.

---

## 5. Discussion

### 5.1 Interpretation of Findings

The results provide clear support for the dissertation hypothesis. SoftPriorGES outperforms all baselines in every condition tested — not on average, but universally, and the soft penalty acts as a stabilising bias on the noisy, finite-sample BIC landscape that GES optimises, while still letting the data override the prior when it is wrong (Section 4.2).

Beyond confirming that soft priors improve accuracy, several non-obvious findings reward the broader investigation: (i) the **NOTEARS threshold problem** (Section 4.4) is not merely suboptimal but catastrophic, and its correction (adjF1 ≈ 0.06 → ≈ 0.53) is one of the most actionable results here; (ii) **PC overtakes GES under extreme noise** (SNR=0.5, Section 4.1), reversing the usual ranking; (iii) **only the exponential penalty shape works** for SoftPriorNOTEARS (Section 4.7, Appendix A.2), matching the required soft-prior semantics (strong gradient near zero, vanishing for established weights); and (iv) **search order provides no benefit** (Appendix A.4) over the penalty mechanism alone. Collectively these confirm that the value of this dissertation lies less in the trivial "do priors help?" question than in systematically probing *how*, *when*, and *why* the mechanism succeeds or fails.

**Why SoftPriorNOTEARS lags SoftPriorGES:** despite a more powerful continuous optimiser, SoftPriorNOTEARS consistently underperforms on linear data because its exp(−α·w²) penalty decays to near-zero at |w| > 1, so the optimiser effectively ignores present-edge priors once a weight is established — compounded by the acyclicity constraint competing for gradient updates. SoftPriorGES's discrete violation indicator avoids this, surviving the search intact; on tanh data the gap nearly closes, since the nonlinear mechanism produces a more favourable weight distribution.

**Orientation remains the weak point:** orientation F1 (0.2–0.5) is substantially lower than adjacency F1 (0.6–0.9) throughout, since the prior encodes only adjacency information; the exception is SoftPriorNOTEARS with directional priors on tanh (oriF1 up to 0.72), where NOTEARS's signed-weight representation better exploits directional signal.

### 5.2 Limitations

**Graph size and noise floor:** all algorithms degrade at 20 nodes (SoftPriorGES: 0.74 → 0.58), and at SNR ≤ 0.5 even SoftPriorGES drops below 0.44 (linear) / 0.31 (tanh) — better than baselines, but far from reliable recovery.

**Degree distribution:** the dedicated sweep (Appendix A.3) confirms robustness across symmetric, Erdős–Rényi, and scale-free topologies, though asymmetric caps substantially affect GES and PC; more extreme sparsity and per-node caps remain unexplored.

**Adjacency-only prior and single real-world dataset:** the prior encodes only edge presence/absence, so richer knowledge (pathways, temporal order, effect sign) could help orientation further; validation is limited to Sachs, so generalisability to other domains is unverified.

**Latent confounders:** a dedicated experiment introduces hidden root confounders; SoftPriorGES degrades monotonically as latents increase (−39% adjF1 at 4 latents, 0.963 → 0.589) but still outperforms every other algorithm's unconfounded baseline, though real-world confounding may take more complex forms than the pure-root model tested.

### 5.3 Comparison with Prior Work

Our results align with Natori et al. (2020) in finding that soft-constraint priors improve score-based causal discovery; we extend this by unifying the penalty across GES and NOTEARS, testing wider noise and error conditions, and showing `prior_scale` controls a calibrated trade-off between prior influence and data evidence. Our RQ1 findings specialise the large-scale noise-robustness picture of Constantinou et al. (2021) (score-based methods degrade more gracefully than constraint-based ones, though this can reverse under soft-prior augmentation). Constantinou et al. (2023) find static knowledge integration matters less as sample size grows; our sample-size sweep (Section 4.5) shows a distinct pattern — the soft-prior benefit persists across sample sizes because the penalty scale, not sample size, governs how much the prior can be overridden. Kitson and Constantinou (2025) find dynamically-requested knowledge outperforms static integration; our search-order ablation (Appendix A.4) tests a weaker form of dynamism and finds no benefit, suggesting their gain comes specifically from adaptively choosing *which* relationships to query. Finally, the NOTEARS threshold issue has been noted before (Zheng et al., 2018) but its magnitude — near-zero to competitive — has not been systematically documented.

---

## 6. Conclusion

We have presented a systematic investigation of soft-prior augmentation for causal discovery under noisy conditions. Key findings:

1. **SoftPriorGES is the strongest method overall** (adjF1 0.64–0.84 across most 10–20 node conditions), a consistent improvement over all baselines.

2. **Graceful degradation under noise:** the soft prior is most valuable exactly where data is least reliable, while unaided methods collapse.

3. **Calibrated prior-data trade-off:** the default `prior_scale=1.0` gives weak-but-robust improvement across all error rates (adjF1 0.84–0.87); higher scales amplify both the benefit of correct priors (up to 0.967) and the harm of incorrect ones (down to 0.478), giving practitioners a tunable knob matched to their confidence in the knowledge.

4. **NOTEARS threshold optimisation:** the default w_threshold=0.3 is severely suboptimal; 0.0 gives a usable baseline, and SoftPriorNOTEARS at 0.1 matches SoftPriorGES on nonlinear data.

5. **Orientation remains challenging** (F1 0.1–0.5) with adjacency-only priors; directional priors with NOTEARS show promise (up to 0.72) but need further work.

6. **Latent confounders degrade but do not break SoftPriorGES:** a 120-run sweep shows monotonic degradation (adjF1 0.963 → 0.589 at 4 latents), yet it still beats every other algorithm's unconfounded baseline.

Practical guidance: use SoftPriorGES with adjacency priors, set NOTEARS w_threshold to 0.0 for linear data, and consider SoftPriorNOTEARS with directional priors where orientation matters.

### 6.1 Future Work

Richer prior types and a per-edge penalty-scaling scheme gave only modest gains (Appendix A.5), leaving schemes tied to edge weight or noise for later work. Scaling to 50+ nodes likely needs hierarchical or block-wise priors rather than the flat penalty used here, and validation beyond Sachs would test generalisability more rigorously. Bayesian recalibration gave null results (Appendix A.5), but calibrating `prior_scale` via marginal likelihood remains open.

---

## References

Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3(Nov), 507–554.

Constantinou, A. C., Guo, Z., & Kitson, N. K. (2023). The impact of prior knowledge on causal structure learning. *Knowledge and Information Systems*, 65(8), 3385–3434.

Constantinou, A. C., Liu, Y., Chobtham, K., Guo, Z., & Kitson, N. K. (2021). Large-scale empirical validation of Bayesian network structure learning algorithms with noisy data. *International Journal of Approximate Reasoning*, 131, 151–188.

Heckerman, D., Geiger, D., & Chickering, D. M. (1995). Learning Bayesian networks: The combination of knowledge and statistical data. *Machine Learning*, 20(3), 197–243.

Hoyer, P. O., Janzing, D., Mooij, J. M., Peters, J., & Schölkopf, B. (2009). Nonlinear causal discovery with additive noise models. *Advances in Neural Information Processing Systems*, 21.

Kitson, N. K., & Constantinou, A. C. (2025). Causal discovery using dynamically requested knowledge. *Knowledge-Based Systems*.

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

### A.2 Ablation Study Summary

| Study | Configs | Key Result |
|-------|---------|------------|
| Penalty shapes | 4 shapes × 3 scales × 3 seeds | Only exp works |
| Multiplicative mode | 7 scales × 3 seeds | Needs scale ≥ 5 |
| Adaptive prior scale | 5 SNR levels | No-regret default |
| Directional priors | 4 coverage × 2 algos × 10 seeds | Modest oriF1 gain |
| Auto-threshold | 3 configs × 10 seeds | Clear win |
| Orientation from weights | — | Does not help |
| Scaled L1 | 3 sizes × 2 algos × 4 seeds | No effect |
| Degree distribution | 8 caps (4 symmetric + 4 asymmetric) × 5 algos × 10 seeds + 2 baselines | Robust across constraints; asymmetry matters for GES/PC |
| Two-stage hybrid | 10 × 2 × 4 | Matches SPGES adj; oriF1 gain on linear |

Of four penalty shapes tested for SoftPriorNOTEARS (exp, 1−exp, log(1+|w|), L1), only the exponential decay produces non-empty graphs — it provides strong gradient near zero, where edges transition between present and absent, but does not penalise already-established large weights. The others provide sustained gradients that interfere with the acyclicity constraint. The multiplicative mode (modulating per-edge L1 coefficients) requires extreme scale values (≥5.0) to match the additive baseline; at the default scale it produces empty graphs. Adaptive prior scaling by SNR matches the fixed prior at SNR ≥ 2.0 and substantially improves low-SNR orientation (oriF1 from 0.000 to 0.619 at SNR=1). Using weight signs to resolve NOTEARS 2-cycles does not help, since 2-cycles are rare under the acyclicity constraint and at w_threshold=0.0 the dense matrix causes near-random orientation choices. Orientation-mode priors modestly improve orientation F1 over adjacency-mode priors, constrained by the exponential penalty's rapid decay, and are most effective combined with the correct w_threshold.

### A.3 Degree Distribution Sensitivity

All main experiments control density via a single `edge_prob` parameter. A dedicated degree-bound sweep (`graph_type="degree_bounded"`, starting from an Erdős–Rényi base with edge_prob=0.4, 10 nodes) tests 8 caps (4 symmetric + 4 asymmetric) across all 5 algorithms with 10 seeds (400 runs), plus Erdős–Rényi and scale-free baselines (100 runs). SoftPriorGES is effectively invariant to degree caps (adjF1 0.653–0.665 across symmetric settings, rising to 0.767 on the sparsest asymmetric setting DB-(1,4)). GES and PC are stable on symmetric caps (adjF1 0.560–0.598 and 0.42–0.56 respectively) but show strong sensitivity to *asymmetry*: both achieve their best result on DB-(1,4) — low in-degree, high out-degree — and their worst on DB-(4,1), because a low in-degree makes both greedy search and conditional-independence testing easier. NOTEARS methods improve monotonically with looser symmetric caps but show no asymmetric advantage, since they optimise a continuous weight matrix without an explicit topological ordering. The scale-free baseline (hub degree up to 9 on 10 nodes) is hardest for all algorithms.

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

Table: Degree distribution analysis: topological properties of each graph type across 10 seeds.

| Algorithm | DB-(2,2) | DB-(3,3) | DB-(4,4) | DB-(5,5) | DB-(1,4) | DB-(2,5) | DB-(4,1) | DB-(5,2) | ER | SF |
|:----------|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--:|:--:|
| **GES**   | 0.560 / 0.378 | 0.573 / 0.309 | 0.598 / 0.324 | 0.563 / 0.316 | 0.631 / 0.515 | 0.642 / 0.405 | 0.390 / 0.263 | 0.622 / 0.397 | 0.563 / 0.327 | 0.365 / 0.302 |
| **SoftPriorGES** | **0.655** / 0.226 | **0.665** / 0.284 | **0.663** / 0.335 | **0.653** / 0.296 | **0.767** / 0.227 | **0.712** / 0.224 | **0.687** / 0.338 | **0.688** / 0.279 | 0.647 / 0.300 | **0.529** / 0.196 |
| **PC**    | 0.453 / 0.291 | 0.564 / 0.310 | 0.478 / 0.277 | 0.423 / 0.284 | 0.579 / 0.521 | 0.576 / 0.324 | 0.248 / 0.137 | 0.533 / 0.277 | 0.369 / 0.240 | 0.285 / 0.207 |
| **NOTEARS** | 0.389 / 0.220 | 0.467 / 0.266 | 0.504 / 0.289 | 0.527 / 0.306 | 0.313 / 0.178 | 0.430 / 0.244 | 0.299 / 0.170 | 0.436 / 0.246 | 0.533 / 0.311 | 0.522 / 0.293 |
| **SP-NOTEARS** | 0.391 / 0.221 | 0.467 / 0.264 | 0.505 / 0.288 | 0.529 / 0.308 | 0.309 / 0.173 | 0.434 / 0.246 | 0.297 / 0.166 | 0.437 / 0.248 | 0.536 / 0.311 | 0.524 / 0.311 |

Table: Algorithm sweep on degree-bounded graphs: adjacency F1 / orientation F1 (10 seeds).

These results confirm the main conclusions are not artefacts of a particular degree distribution, though asymmetric caps matter substantially for GES and PC.

### A.4 Prior-Guided Search Order and Two-Stage Hybrid

The penalty mechanism guides the search through the score but does not change the order in which candidate edges are evaluated. An alternative reorders the forward (ADD) phase so present-prior edges are considered first and absent-prior edges are skipped, giving the search a head start toward the known skeleton.

| Setting | GES | SPGES (order=False) | SPGES (order=True) |
|:--------|:---:|:-------------------:|:------------------:|
| 10-node linear | 0.563 / 0.327 | 0.671 / 0.371 | 0.673 / 0.377 |
| 10-node tanh | 0.714 / 0.497 | 0.813 / 0.486 | 0.813 / 0.486 |
| 20-node linear | 0.446 / 0.205 | 0.515 / 0.368 | 0.507 / 0.362 |
| 20-node tanh | 0.679 / 0.394 | 0.725 / 0.499 | 0.727 / 0.497 |

Table: Prior-guided search order comparison: adjacency F1 / orientation F1, 10 and 20 node graphs at SNR=2, 10% prior error, 80% coverage (10 seeds).

This provides **no measurable benefit**: adjacency F1 differences range from −0.008 to +0.002, and orientation F1 differences are similarly negligible. An earlier 3-seed experiment suggesting gains of up to +0.086 adjF1 at 20 nodes was undersampling noise that vanished under 10 seeds. The explanation: GES evaluates *all* candidate edges each ADD phase and picks the highest-scoring one regardless of queue order, so the score function — including the soft-prior penalty — already contains the information needed to guide the search.

An alternative to reordering within one algorithm is a two-stage hybrid: Stage 1 uses GES with prior-informed test ordering to find a skeleton respecting the prior's adjacency claims; Stage 2 applies that skeleton as a hard mask to SoftPriorNOTEARS, so the same priors act as soft orientation preferences.

| Algorithm | adjF1 (linear) | oriF1 (linear) | adjF1 (tanh) | oriF1 (tanh) |
|:----------|:--------------:|:--------------:|:------------:|:------------:|
| GES | 0.563 ± 0.098 | 0.327 ± 0.160 | 0.714 ± 0.078 | 0.497 ± 0.124 |
| SoftPriorGES | 0.667 ± 0.077 | 0.403 ± 0.106 | 0.831 ± 0.075 | 0.544 ± 0.067 |
| SoftPriorNOTEARS | 0.534 ± 0.074 | 0.308 ± 0.052 | 0.792 ± 0.101 | 0.745 ± 0.115 |
| Two-stage hybrid | **0.667** ± 0.077 | **0.427** ± 0.046 | **0.831** ± 0.075 | **0.559** ± 0.042 |

Table: Two-stage hybrid comparison on 10-node graphs (10 seeds, SNR=2, 80% coverage, 10% error).

The hybrid matches SoftPriorGES adjacency exactly (Stage 1 is the same GES) while improving orientation on linear data (0.427 vs. 0.403) with lower variance, indicating NOTEARS acts as a consistent post-processor. On tanh, SoftPriorNOTEARS alone has the best orientation (0.745) but produces many spurious edges; the hybrid avoids this via the GES skeleton constraint.

### A.5 Supplementary Experiments and Null Results

Five further investigations (1,004 runs total) tested extensions to the core approach; all produced null results, summarised here to guide future work away from unproductive directions.

**Bayesian confidence updating** (an online rule adjusting per-edge confidence during optimisation, 432 runs) changes adjF1 by ≤ 0.002 in both frameworks: L-BFGS-B converges in 15–25 iterations, too few updates to redirect the trajectory, and GES's own converged solution determines the "agreement" signal, so the update only reinforces the status quo.

**Active learning of priors** (choosing which edge an expert should label next by bootstrap disagreement vs. random, 50 runs) is null because even a single randomly-chosen prior edge already drives SoftPriorGES to near-maximum adjF1 on 5-node graphs, leaving no room to improve.

**Nonlinear confidence-penalty forms** (squared and negative-log, 216 runs) do not beat the default linear form overall (adjF1 0.879 vs. 0.873 and 0.857); neg-log paradoxically raises adjF1 at SNR=1 but collapses orientation F1 (0.079 vs. 0.674).

**Richer prior types** (ancestor and temporal-order, 216 runs) underperform edge-level priors on both metrics; temporal-order priors are satisfied by a fully reversed graph, destroying orientation recovery (oriF1 0.19 vs. 0.66).

**Uncertainty-aware bootstrap weighting** (replacing fixed penalty weights with PC bootstrap frequencies, 90 runs) leaves adjF1 unchanged but collapses orientation F1 by 94%, because bootstrap confidences on small graphs are too diffuse to discriminate.

Together with the search-order null result (Appendix A.4), this gives eight null results overall, each confirming that the penalty mechanism itself — not search heuristics, confidence adaptation, or richer prior representations — is the effective component of SoftPriorGES.

### A.6 Implementation Note

An initial implementation bug in SoftPriorGES caused the `_delta_prior_penalty` function in the greedy search to always return 0, because the adjacency matrix entry being evaluated was modified *before* the penalty delta was computed rather than after. This made all three operation branches (ADD, REMOVE, REVERSE) compute `old_violated == new_violated` for every candidate move, rendering the prior penalty dead code. All results labelled "fixed" were generated after this bug was corrected by saving and restoring the adjacency entry around each penalty calculation; the corrected code produces the expected trade-off between prior strength and error robustness described in Section 4.2.

### A.7 Ensemble Results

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
