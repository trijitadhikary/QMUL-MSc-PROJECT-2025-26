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

**Implementation (\~3,600 lines of Python)**

Here\'s a breakdown of what\'s actually been built:

**Data Generation**

- Linear-Gaussian SEMs with configurable additive and measurement noise
  (SNR-controlled). You can dial the signal-to-noise ratio to simulate
  different levels of data corruption.

- Nonlinear variants too --- tanh, quadratic, and cubic mechanisms ---
  so the experiments aren\'t limited to the easy linear case.

- A prior knowledge generator that samples edge-level statements from
  the ground truth DAG, with controllable coverage (how many edges you
  know about), error rate (how many of those are wrong), and three
  confidence schemes: fixed, uniform random, and tiered.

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

**Evaluation & Experiment Runner**

- Structural Hamming Distance (SHD), adjacency precision/recall/F1, and
  orientation precision/recall/F1 are all computed via a unified metrics
  module.

- A parameterised experiment runner handles noise sensitivity, prior
  quality, scale, sample-size, and threshold sweeps, returning results
  as a pandas DataFrame.

- **105 tests, all passing** --- covers generators, algorithms, metrics,
  sweep builders, and the entry point.

**Scaled Experiments (10--20 nodes)**

Three scaled sweeps have been implemented and run:

- **Scale sweep** --- 10, 15, and 20 nodes × linear/tanh × all 5
  algorithms (PC, GES, NOTEARS, SoftPriorGES, SoftPriorNOTEARS) × 3 SNR
  levels × 10 seeds.

- **Fine noise sweep** --- 10 nodes × 5 SNR levels (clean, 4, 2, 1, 0.5)
  × all 5 algorithms × linear/tanh × 10 seeds.

- **Sample size sweep** --- 10 nodes × 4 sample sizes (100, 300, 1000,
  5000) × all 5 algorithms × SNR=2 × linear × 10 seeds.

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

**What's Next**

1.  ~~**Fix NOTEARS numerical stability** --- gradient clipping, overflow
    guards, and better initialisation have been implemented. 30/30 runs
    succeed with no overflow warnings.~~ **Done.**

2.  ~~**Scale up the experiments** --- scale, fine noise, and sample
    size sweeps have been implemented and run on 10--20 nodes.~~
    **Done.**

3.  **Properly analyse the existing results** --- the CSV outputs are
    there but haven't been interpreted beyond the summary tables above.
    There's more signal to extract, especially around per-mechanism and
    per-noise-level breakdowns.

4.  **Start writing** --- the implementation and initial results are
    solid enough to start drafting the methodology and early results
    sections of the dissertation.

5.  **Real-world dataset** --- evaluate on a gene regulatory network or
    similar real-world causal graph to validate findings beyond
    synthetic data.

**Repository**

All code is on GitHub: trijitadhikary/QMUL-MSc-PROJECT-2025-26
