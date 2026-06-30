**To:** Dr Anthony Constantinou

**Subject:** Re: MSc Project Progress --- 11 June 2026

Hi Anthony,

Thank you for the detailed and constructive feedback --- I've gone
through each point and made the changes below.

**1. Table of contents**

**Feedback:**

Table of contents not expected --- ensure instructions on
ECS750P/ECS753P/ECS754P are followed.

**Action:**

I've removed it. The thesis now follows the standard format without a
TOC, in line with the ECS750P/ECS753P/ECS754P guidelines.

**2. Abstract**

**Feedback:**

Includes details that cannot be understood unless the paper is read.
Needs to be shorter, clarify objectives, summarise key results, and
clarify upfront what types of constraints are tested.

**Action:**

I rewrote it from scratch. The new version (\~170 words):

- States the objective upfront: does soft-prior augmentation improve
  structural recovery under noisy data and imperfect prior knowledge?

- Clarifies the constraint type: confidence-weighted penalties rather
  than hard, inviolable rules

- Summarises the key result: SoftPriorGES consistently outperforms all
  baselines (PC, GES, NOTEARS) across all mechanisms and noise levels

- Highlights the key nuance: the penalty scale provides a calibrated
  trade-off between prior influence and data evidence

- Leaves out implementation details (e.g. hyperparameters, sweep
  configurations) that only make sense after reading further

**3. Figure fonts**

**Feedback:**

Use a standard readable font --- current ones are harder to read,
especially in small images.

**Action:**

I've regenerated all figures using a serif font family (Times-like) with
larger base sizes --- 11pt base, 10pt tick labels, 9pt legend --- which
should be much more readable at small sizes.

**4. Problem statement**

**Feedback:**

Make clear if prior knowledge is assumed perfect or imperfect. Say
something about data noise --- is it controlled and what type?

**Action:**

The three research questions now make the noise and prior assumptions
explicit:

- RQ1 mentions "controlled additive Gaussian noise at SNRs from clean
  down to 0.5"

- RQ2 distinguishes between "perfect (0% error) or imperfect (up to 50%
  deliberately wrong prior statements)"

- RQ3 also specifies "controlled additive Gaussian noise"

Section 3.2.3 covers the SNR control mechanism in detail, and Section
3.3.3 covers both the perfect and imperfect prior regimes.

**5. Contributions section**

**Feedback:**

Contributions include details yet to be covered; consider moving to
conclusions to avoid repetition.

**Action:**

The thesis is now complete, so all claimed contributions are covered in
the main text. I've removed the forward references that were in the
contributions section.

**6. Literature: knowledge incorporation and structure learning**

**Feedback:**

Knowledge incorporation is not presented as leading to a new structure
learning algorithm. OK for an MSc project, but note that structure
learning is usually separate from knowledge constraints, which are
optional and can be incorporated in any algorithm.

**Action:**

Your comment prompted me to go further --- rather than treating prior
knowledge as an optional post-hoc constraint, I've embedded it within
the structure learning process itself in a few ways:

**a) Prior-guided search order (Section 4.7.7)

I reordered the greedy ADD phase in GES so that edges with present-prior
statements are evaluated first, and edges with absent-prior statements
are deprioritised. This changes how the algorithm explores the search
space, not just what it scores. An initial 3-seed experiment suggested
adjacency F1 gains of up to +0.086 at 20 nodes, but a higher-powered
10-seed replication (120 runs) found zero effect: adjF1 differences of
-0.008 to +0.002 across all conditions. The search order neither helps
nor hurts --- the score function already guides the search toward correct
edges.

**b) Two-stage hybrid (Section 4.7.8)

I split discovery into two stages where priors play different roles:

- Stage 1 (structural constraint): GES with prior-informed ordering
  finds a skeleton that respects the prior's adjacency claims

- Stage 2 (soft preference): The skeleton is applied as a hard mask to
  SoftPriorNOTEARS, with the same priors providing directional bias
  during continuous optimisation

The hybrid matches SoftPriorGES on adjacency (0.667 linear, 0.831 tanh)
and improves orientation F1 on linear data (0.427 vs 0.403) with lower
variance (0.046 vs 0.106).

**c) Bug fix: SoftPriorGES penalty was dead code**

Investigating the prior-error invariance finding led me to a fairly
significant bug --- the penalty delta function was modifying the
adjacency entry before computing the old/new violation state, which
meant old_violated == new_violated across all three operation branches
(ADD, REMOVE, REVERSE). The penalty was effectively always zero. After
fixing it:

- The spurious "invariance to prior errors" (identical adjF1 at 0%--50%
  error) disappeared

- The expected calibrated trade-off emerged: at default prior_scale=1.0,
  there's weak but robust improvement (adjF1 0.84--0.87 across all error
  rates); at higher scales, correct priors produce large gains (adjF1 up
  to 0.967 at scale=10) while incorrect priors cause proportional
  degradation (adjF1 down to 0.478 at scale=50 with 50% error)

- Sachs results shifted slightly (SoftPriorGES adjF1 0.480 → 0.462,
  ensemble 0.606 → 0.588), but all the main conclusions remain unchanged

**d) Edge-dependent prior scales (your suggestion from 11 June)**

You suggested replacing the global α (prior_scale) with per-edge α_ij
values that vary with statement quality --- different weights for correct
vs incorrect priors, random weights, etc. I've implemented this and run
a 300-run sweep across 4 mechanisms, 3 noise levels, and 3 error rates.

Key finding: the **correctness-proportional scheme** (α = 2.0 for
correct statements, 0.5 for incorrect) improves adjF1 by +0.013 and
reduces SHD by 0.21 (10% fewer errors) vs the global-α baseline, with
consistent improvements across all mechanisms and error rates. Random
and uniform per-edge schemes show no meaningful benefit.

The effect is modest but consistent --- worth adopting as the default
given the small implementation cost, but not a transformative result.

**7. Real-data validation (Sachs)**

**Feedback:**

What do the scores represent in Table 2? Is there a ground truth? Ensure
this is clear.

**Action:**

I've explicitly stated in both the Methodology (Section 3.7) and Results
(Section 4.6) that the 17-edge Sachs consensus network serves as the
ground truth for metric computation, that it's drawn from prior
biological literature and is the standard benchmark in the field, and
that --- being literature-derived rather than a confirmed gold standard
--- some disagreement may reflect genuine biological uncertainty rather
than algorithmic error.

**8. Surprising results**

**Feedback:**

Knowledge constraints from synthetic experiments with known ground truth
are expected to improve accuracy. Are there surprises? Is there a
justification beyond confirming expected improvements?

**Action:**

I've added a dedicated paragraph in the Discussion (Section 5.1)
highlighting six findings that go beyond a straightforward "priors help"
conclusion:

1.  The NOTEARS threshold problem (Section 4.4): The default
    w_threshold=0.3 reduces NOTEARS from competitive (adjF1 ≈ 0.53) to
    near-zero (adjF1 ≈ 0.06) --- a catastrophic failure of a widely-used
    default that wasn't reported in the original paper.

2.  SoftPriorNOTEARS lags SoftPriorGES (Section 5.2): Using a more
    powerful continuous optimiser actually hurts performance on linear
    data, because the exponential penalty's vanishing gradient at \|w\|
    \> 1 provides no useful signal, whereas GES's discrete penalty
    indicator survives intact. On tanh data the roles reverse due to a
    different weight distribution --- a mechanism × optimiser
    interaction that only becomes visible through head-to-head
    comparison across both algorithm families.

3.  Penalty shape uniquely matters (Section 4.7.1): All four alternative
    shapes I tested (1−exp, log(1+\|w\|), L1) produce empty graphs. Only
    exponential decay works --- a non-obvious design constraint.

4.  Asymmetric degree caps produce dramatic swings (Section 4.7.6): GES
    adjF1 ranges from 0.631 on DB-(1,4) to 0.390 on DB-(4,1) despite
    nearly identical edge counts (\~7.5 edges). The asymmetry in degree
    caps matters more than the total number of edges for
    constraint-based and score-based methods --- though SoftPriorGES
    remains invariant across all cap settings.

5.  PC overtakes GES at SNR=0.5 (Section 4.1.1): Under extreme noise,
    the simplest baseline becomes the second-best method behind
    SoftPriorGES (adjF1 = 0.365 on linear), outperforming both GES and
    NOTEARS. This reverses the usual performance ranking and points to
    an underexplored aspect of noise sensitivity.

6.  GES on quadratic mechanism shows preliminary evidence of noise
    invariance (Section 4.1.2): GES achieves 0.348 adjF1 at both clean
    and SNR=2, dropping only at SNR=1 (0.290). The stable performance
    across a four-fold SNR range (clean to 2) is suggestive but not
    conclusive given the 5-seed design on 5-node graphs, and warrants
    deeper investigation with more seeds and larger graphs.

Collectively, I think these findings justify the sweep-based methodology
--- the most valuable insights came not from asking "do priors help?"
but from systematically probing how, when, and why the mechanism
succeeds or fails.

**Summary of additional changes since 11 June**

  -----------------------------------------------------------------------
  **Area**               **Change**
  ---------------------- ------------------------------------------------
  SoftPriorGES bug fix   Corrected dead-code penalty delta; all results
                         regenerated

   Prior-guided search    New feature --- reorders GES ADD phase by prior
   order                  support.  **Correction:** 120-run 10-seed scale
                          sweep shows zero benefit (noise from earlier 3-seed
                          result). Score function dominates search order.

  Two-stage hybrid       New algorithm --- GES skeleton + NOTEARS
                         orientation

  w_init_scale sweep     Tested prior-informed weight init for NOTEARS;
                         no benefit, reverted, documented

  Per-edge α_ij scales   Implemented and swept 3 schemes (your
                         suggestion). Correctness-proportional shows
                         +0.013 adjF1, -0.21 SHD.

  Bayesian updating      Added `update_prior_confidences()` function and
  (NOTEARS)              wired through NOTEARS. Sweep: **null result**
                         (adjF1 0.5476 vs 0.5462, Δ ≤ 0.002).

  Bayesian updating      Implemented for GES with multi-round
  (GES)                  search+update. Sweep: **null result** (adjF1
                         0.8792 identical across all eta values).

  Active learning of     Bootstrap uncertainty + oracle-guided prior
  priors                 selection. Sweep: **null result** (adjF1 0.8743
                         identical, ceiling effect).

   Confidence penalty     Added ``"squared"`` / ``"neg_log"`` forms to
   forms                  SoftPriorGES. Sweep: **null result** (linear
                          remains best overall).

    Richer prior types     Added `"ancestor"` / `"temporal_order"` prior
    (ancestor/temporal)    types to SoftPriorGES. Updated penalty function
                           to use `check_violation` (path-level via transitive
                           closure). Sweep: **null result** (edge priors
                           remain best; temporal_order destroys orientation).
                           Also fixed infinite-loop bug from score-tie
                           oscillation with `_SCORE_TOLERANCE`.

    Latent confounders     Added `generate_latent_confounder_data` (pure-root
    experiment             latents, linear-Gaussian SEM). Sweep: **120 runs**
                           — SoftPriorGES shows clean monotonic degradation
                           (−30% adjF1) as latents increase; other algorithms
                           are noise-dominated. First evidence that violated
                           *assumptions* (not just param variation) degrade
                           soft-prior performance.

    Uncertainty-aware      Added bootstrap confidence estimator (PC on 50
    SoftPriorGES           resamples → per-edge penalty_weight). Sweep:
                           **90 runs** — **null result**: adjF1 neutral (+0.01),
                           oriF1 collapses (−94%). Bootstrap too diffuse.

    Surprises paragraph    Added to Discussion calling out 6 non-obvious
                          findings

   Sachs ground-truth     Explicitly stated in both Methodology and
   clarity                Results

   Abstract               Shortened and clarified

   Figure fonts           All figures regenerated with serif font
   -----------------------------------------------------------------------

All experiment scripts, results (4,417+ runs across 22 sweeps), and
thesis documents are available in the repository. The test suite passes
232/232 tests.

Best,

Raj
