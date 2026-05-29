***School of Electronic Engineering and Computer Science***

***Queen Mary University of London***

**MSc PROJECT DEFINITION**

**2025-26**

+-----------------------------------------------------------------------+
| **Project Title:** Improving Causal Discovery under Noisy Data and    |
| Partial Prior Knowledge                                               |
|                                                                       |
| **Supervisor:** Dr Anthony Constantinou                               |
|                                                                       |
| **Student name:** Trijit Reet Adhikary                                |
|                                                                       |
| **Student e-mail:** ec21436@qmul.ac.uk                                |
+=======================================================================+

## MOTIVATION AND BACKGROUND

Causal discovery concerns the problem of recovering underlying causal
relationships from data, most commonly represented using directed
acyclic graphs (DAGs). A wide range of approaches has been proposed over
the years. Constraint-based methods, such as PC and FCI, rely on
conditional independence tests to infer the presence and orientation of
edges. Score-based approaches, including GES, instead search for a graph
that optimises a global scoring criterion. More recently, hybrid methods
such as MMHC and continuous optimisation approaches like PC-NOTEARS have
attempted to combine elements of both perspectives.

Although these methods are well studied, they are often evaluated under
assumptions that appear somewhat optimistic. Many benchmark studies
assume large sample sizes, low levels of measurement noise, and either
no background knowledge or knowledge that is fully reliable. Under these
conditions, several algorithms---particularly constraint-based
ones---can recover causal structure with reasonable accuracy. In
practice, however, these assumptions rarely hold.

Real-world data tend to be noisy and imperfect. Measurement error is
common, relationships may deviate from simple linear forms, and prior
knowledge, when available at all, is often incomplete or uncertain.
Empirical results from additive noise model studies suggest that even
moderate noise levels can make causal direction identification
unreliable, sometimes leading to failure in settings involving only two
variables. At the same time, there is growing evidence that
incorporating background knowledge can improve both accuracy and
efficiency, especially in applied domains such as healthcare or biology.
A recurring limitation, however, is that many existing methods assume
this knowledge should be enforced strictly.

This project is motivated by the tension between these two observations.
On the one hand, noise degrades performance; on the other, prior
knowledge is helpful but rarely trustworthy enough to be treated as
ground truth. Rather than treating these issues as secondary concerns,
the project takes them as its starting point.

## PROJECT AIMS:

The aim of this project is to investigate how causal discovery methods
can be made more reliable on noisy, real-world data by incorporating
partial and uncertain prior knowledge in a principled but flexible
manner.

## PROJECT OBJECTIVES:

- To review and critically evaluate constraint-based, score-based, and
  hybrid causal discovery methods, with particular attention to their
  sensitivity to noise and their treatment of background knowledge.

- To empirically analyse how varying levels of measurement noise and
  imperfect prior knowledge affect the quality of learned causal
  structures in controlled synthetic settings.

- To design or adapt a causal discovery approach that allows prior
  knowledge to influence learning as a soft, confidence-weighted
  preference rather than a hard constraint, where prior confidence
  weights reflect the researcher's assessed reliability of each piece of
  domain knowledge, and where the balance between prior and data-driven
  evidence is adjusted based on local data support.

- To implement the proposed method and evaluate it on both synthetic
  data and selected real-world datasets.

- To compare the proposed approach against established baselines using
  standard structural accuracy metrics and, where feasible,
  causal-effect--oriented evaluations.

> **How this project will be aligned with the learning outcomes of my
> programme of study:**
>
> This project aligns with the MSc programme learning outcomes by
> requiring the application of advanced machine learning and
> probabilistic reasoning techniques, critical evaluation of current
> research literature, and independent problem solving. It strengthens
> skills in statistical modelling, algorithmic implementation, and
> experimental analysis, while also developing research communication
> skills through formal documentation and presentation of results.

## METHODOLOGY:

### Scope and Research Questions

To keep the project tractable within the available timeframe, the scope
is restricted along several dimensions.

Data type:\
The focus will be on continuous, tabular observational data generated
from structural equation models (SEMs) with additive noise. Both linear
relationships and simple nonlinear variants will be considered.

Graph class:\
The primary emphasis will be on directed acyclic graphs without explicit
modelling of latent confounders. While hidden variables are clearly
important in many real applications, they will be treated as a
limitation rather than explicitly addressed in the core experiments.

Algorithm families:

- *Constraint-based:* PC, with FCI included mainly for contextual
  comparison in the literature review and, where feasible, limited
  baseline experiments.

- *Score-based:* GES or a closely related variant.

- *Hybrid:* Continuous optimisation approaches such as PC-NOTEARS.

Based on this scope, the project is guided by the following **research
questions**:

- How does increasing measurement noise affect structural accuracy and
  edge orientation across commonly used causal discovery algorithms?

- Under what conditions does partial prior knowledge improve
  performance, and when does it instead become harmful---particularly
  when some of that knowledge is incorrect?

- Can treating prior knowledge as soft, confidence-weighted preferences
  --- where the balance between prior influence and data evidence is
  **adaptively managed** --- lead to more stable causal graphs in noisy
  settings compared to methods that enforce prior knowledge as hard
  constraints?

### MAIN STEPS

### Literature Review

The project will begin with a focused review of relevant literature,
covering:

- Constraint-based methods such as PC and FCI, including their
  assumptions, conditional independence tests, and known robustness
  issues.

- Score-based methods, including GES, with attention to scoring criteria
  such as BIC and the practical implications of heuristic search.

- Hybrid and continuous optimisation approaches such as NOTEARS and
  PC-NOTEARS, which enforce acyclicity through differentiable
  constraints.

- Approaches for integrating prior knowledge, including frameworks that
  encode domain information as hard or soft constraints.

- Empirical studies examining how additive noise affects identifiability
  and edge orientation accuracy.

The outcome of this review will be a structured comparison highlighting
where common assumptions are likely to break down in realistic settings.

### Problem Formalisation

The experimental setting will be defined explicitly.

Data-generating processes.\
Random DAGs with controlled numbers of nodes and edge densities will be
generated, coupled with SEMs using linear or simple nonlinear functions.

#### Noise models.

- Additive noise with varying signal-to-noise ratios.

- Optional measurement error models in which observed variables are
  noisy versions of latent true variables.

#### Prior knowledge representations.

- Hard constraints, such as forbidden edges or partial orderings.

- Soft or uncertain priors, where edges or ancestral relationships are
  associated with confidence weights that influence, but do not dictate,
  the search process. Fixed confidence weights derived from domain
  knowledge or synthetic ground truth will be used as the primary
  mechanism for soft prior integration. As an **optional extension**, if
  time permits, the project will investigate data-driven adjustment of
  these weights based on simple edge-level reliability measures (e.g.,
  test statistics or bootstrap frequencies)

These choices will inform both algorithm design and the experimental
protocol.

### Proposed Method

The proposed method is motivated by the observation that, in many
applied settings, prior knowledge about causal structure is available
but rarely reliable enough to be enforced without qualification.
Treating such information as a hard constraint can make causal discovery
brittle, particularly in the presence of noise. This project therefore
adopts a softer treatment of prior knowledge.

The approach augments an existing score-based or hybrid causal discovery
framework with soft prior constraints. Prior information is encoded as
weighted preferences over graph structures, allowing it to guide the
search while still permitting the data to override weak or incorrect
priors when the evidence supports doing so.

It is important to distinguish two sources of uncertainty that this
project addresses. Prior knowledge from domain experts may itself be
incomplete or incorrect; this is handled by assigning fixed confidence
weights to each prior statement reflecting its assessed reliability.
This is the core mechanism of the approach. Separately, data noise may
reduce the informativeness of statistical tests in certain regions of
the graph. Allowing prior influence to scale with the strength of local
data evidence --- so that priors serve as a useful fallback where data
evidence is weakest --- is a natural extension of this idea, but is
treated as an optional enhancement rather than a core requirement.
Crucially, noisy data does not make the expert's prior knowledge less
reliable; these are independent sources of uncertainty.

#### *Soft-prior--augmented scoring framework*

Let S(G∣D) denote a standard data-driven score for a candidate graph G,
such as BIC.

This score is extended with a prior-based penalty term that encodes a
set of prior statements with associated confidence weights. The
resulting objective can be written in the form

$S_{\text{total}}\left( G\mid D \right) = S\left( G\mid D \right) + \sum_{(i,j) \in \mathcal{P}}^{}\lambda_{ij} \cdot \text{penalty}_{ij}(G)$
,

where $\mathcal{P}$ denotes the set of prior statements and
$\lambda_{ij}$ controls the influence of prior knowledge on edge (i,j).
Violations of high-confidence priors incur larger penalties than
violations of more uncertain priors. Crucially, $\lambda_{ij}$ is a
fixed confidence score reflecting the assessed reliability of the
corresponding prior statement (e.g., derived from domain expertise or
synthetic ground truth). This provides the core mechanism for soft prior
integration. If time permits, an optional extension will investigate
data-driven adjustment of these weights based on local data evidence ---
for example, reducing prior influence when a conditional-independence
test or bootstrap stability score shows strong support for a conflicting
structure --- though this is treated as an exploratory enhancement
rather than a core requirement. The extended score will be optimised
using a standard score-based search procedure such as GES, and where
appropriate integrated into a continuous optimisation framework such as
NOTEARS or PC-NOTEARS by adding the penalty term directly to the
objective function

This formulation does not provide a fully Bayesian treatment of
uncertainty. Instead, it represents a pragmatic compromise between
strict constraint enforcement and ignoring prior knowledge entirely. The
adaptive weighting scheme will be defined using a small number of
thresholds (e.g., "strong", "moderate", "weak" data evidence), allowing
a simple mapping from reliability measure to prior weight. These design
choices will be examined empirically under different noise regimes and
prior-quality settings.

#### *Analysis focus and limitations*

A central focus of the evaluation will be how the method behaves as both
noise levels and prior reliability vary. In particular, the project will
examine whether soft priors lead to more stable or interpretable causal
graphs under moderate noise, and under what conditions performance
begins to deteriorate as priors become overly influential or inaccurate.

Several limitations are acknowledged. The weighting of prior knowledge
remains heuristic, and the approach does not eliminate the risk of bias
when prior information is systematically wrong. In addition, the method
inherits scalability and identifiability constraints from the underlying
score-based or hybrid framework. These limitations reflect broader
trade-offs in practical causal discovery rather than implementation
shortcomings.

#### *Exploratory extensions*

If time permits, limited exploratory adjustments to constraint-based
methods such as PC may be investigated, for example by modifying
significance thresholds or testing alternative dependence measures.
These experiments are intended to provide qualitative insight rather
than form a core contribution.

#### *Relation to Bayesian approaches*

A fully Bayesian causal discovery framework offers a more principled
treatment of uncertainty, but is often computationally demanding and
difficult to scale. For this reason, the present work focuses on a
soft-constraint formulation as a practical approximation suitable for
empirical evaluation within the scope of a postgraduate project.

### Implementation

The project will be implemented in Python, building on existing causal
discovery libraries where appropriate. The codebase will include:

- Synthetic data generation and noise injection utilities.

- A prior knowledge generator that derives priors from ground-truth DAGs
  and introduces controlled errors.

- Wrappers for baseline methods and the proposed approach.

- Evaluation tools for computing structural metrics and running
  parameter sweeps.

Version control will be used throughout to support reproducibility.

### Experimental Evaluation

Synthetic experiments:\
Random DAGs of varying size and density will be generated, followed by
SEM simulations under different noise regimes. Prior knowledge will be
derived from the true graphs and deliberately corrupted to simulate
expert uncertainty.

Metrics:\
Evaluation will include Structural Hamming Distance, precision, recall,
and F1 scores for adjacency and orientation. Robustness will be assessed
by observing how these metrics change as noise and prior reliability
vary.

Real-world case study:\
A real dataset with partially documented causal relationships, such as a
gene regulatory dataset used in existing benchmarks, will be used as a
case study. Prior knowledge will be extracted from domain literature and
encoded as constraints. Results will be assessed quantitatively and
qualitatively, with attention to plausibility and stability.

### Expected Outcomes

The project is expected to produce:

- A critical review of causal discovery methods with emphasis on noise
  sensitivity and prior knowledge handling.

- Empirical insights into how noise and imperfect priors affect
  structural learning.

- A soft-prior--augmented , adaptively weighted causal discovery
  framework that demonstrates improved stability under realistic
  conditions.

- An open-source implementation to support reproducible comparison with
  baseline methods.

## PROJECT MILESTONES

- Completed literature review and problem definition

- Implemented baseline causal discovery algorithms

- Developed enhanced methods incorporating partial prior knowledge

- Experimental evaluation and performance analysis

- Final MSc dissertation and supporting code repository

## REQUIRED KNOWLEDGE/ SKILLS/TOOLS/RESOURCES:

- Knowledge of probability theory, statistics, and machine learning

- Understanding of causal inference and graphical models

- Programming skills in Python

- Experience with scientific libraries (NumPy, SciPy, PyTorch, causal
  discovery libraries)

- Access to academic papers, datasets, and computing resources

## TIMEPLAN

![](media/image1.emf){width="7.180555555555555in"
height="3.7291666666666665in"}

#### References

*(Indicative; to be finalized during the literature review)*

- Spirtes, P., Glymour, C., & Scheines, R. *Causation, Prediction, and
  Search*. MIT Press.

- Chickering, D. M. (2002). Optimal structure identification with greedy
  search. *JMLR*.

- Zheng, X. et al. (2018). DAGs with NO TEARS. *NeurIPS*.

- Kalainathan, D. et al. (2020). Causal discovery toolbox. *JMLR*.

- Schölkopf, B. et al. (2012). On causal and anticausal learning.
  *ICML*.

- Recent work on knowledge-constrained causal discovery (e.g., KCRL).
