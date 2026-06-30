**To:** Dr Anthony Constantinou

**Subject:** Re: MSc Project Progress --- Further Experiments

Hi Anthony,

Hope you\'re well. I\'ve been running a few more experiments since my
last update and wanted to share the results --- would love to hear your
thoughts. I\'ve also attached the revised report.

**1. Richer prior types (ancestor / temporal_order) --- null result**

I extended SoftPriorGES to support ancestor- and temporal_order-type
priors and ran a 216-run sweep. The short version: edge priors are still
the best option.

  -----------------------------------------------------------------------
  **Prior Type**          **adjF1**               **oriF1**
  ----------------------- ----------------------- -----------------------
  Edge (baseline)         0.880                   ---

  Ancestor                0.869                   ---

  Temporal order          ---                     0.19 (vs 0.66 baseline)
  -----------------------------------------------------------------------

Ancestor priors are close to edge priors, which is encouraging.
Temporal_order, though, completely destroys orientation --- oriF1 drops
to 0.19 against a baseline of 0.66. I also caught and fixed an
infinite-loop bug along the way caused by floating-point score-tie
oscillation (resolved with \_SCORE_TOLERANCE=1e-10).

**2. Latent confounders --- positive finding**

This one actually produced something interesting. I built a latent
confounder data generator (pure-root latents, linear-Gaussian SEM) and
ran a 120-run sweep across PC, GES, NOTEARS, and SoftPriorGES at varying
levels of confounding.

  -----------------------------------------------------------------------
  **n_latent**                        **SoftPriorGES adjF1**
  ----------------------------------- -----------------------------------
  0                                   0.963

  1                                   0.782

  2                                   0.638

  4                                   0.589
  -----------------------------------------------------------------------

SoftPriorGES shows clean monotonic degradation --- a \~30% relative drop
from no confounders to four. More importantly, this is the first result
where a violated assumption (causal insufficiency) causes clearly
measurable degradation. What\'s also notable: even at n_latent=4,
SoftPriorGES (adjF1=0.589) still outperforms every other algorithm\'s
unconfounded baseline. I think this is a genuinely useful finding for
the discussion.

**3. Prior search order correction**

I have to walk back the earlier search-order result. The +0.086 adjF1
improvement I reported at 20 nodes was noise from only 3 seeds. When I
re-ran the sweep properly with 10 seeds (120 runs total), the effect
disappears entirely:

  -----------------------------------------------------------------------
  **Condition**                       **Δ adjF1**
  ----------------------------------- -----------------------------------
  All conditions (range)              −0.008 to +0.002

  -----------------------------------------------------------------------

GES\'s score function simply dominates search order. Disappointing, but
good to have caught it with proper statistical power rather than leaving
it in the thesis.

**4. Uncertainty-aware SoftPriorGES --- null result**

I explored an extension idea where each edge\'s penalty is weighted by a
confidence score --- specifically, penalty = confidence × violation,
with confidence estimated from bootstrap resampling frequency (PC on 50
resamples). The intuition was appealing: rather than treating all priors
equally, priors we\'re more certain about would exert stronger
influence. A natural next step would even be updating confidence after
each search iteration, making it a proper SoftPriorGES++ variant.

Unfortunately, the 90-run sweep didn\'t support it:

  -----------------------------------------------------------------------
  **Metric**              **Baseline**            **With Bootstrap
                                                  Confidence**
  ----------------------- ----------------------- -----------------------
  adjF1                   ---                     +0.01 (neutral)

  oriF1                   0.656                   0.041 (−94%)
  -----------------------------------------------------------------------

Adjacency is essentially unchanged, but orientation F1 collapses
completely. The problem seems to be that PC detects edges almost
everywhere in 5-node data, so the bootstrap confidences become too
diffuse and the penalty degenerates into uniform noise rather than
meaningful signal. A null result, but one that I think usefully
characterises the limits of confidence-weighted penalties in small
graphs.

All told, I\'m now at 4,417+ runs across 22 sweeps, and 232/232 tests
pass. The latent confounder finding feels like the most substantive
addition --- happy to discuss any of this when you get a chance.

Best,

Trijit
