# Dissertation Presentation — Anticipated Questions

## Core Methodology

- **Why GES and not an alternative search (e.g., exhaustive, MCMC)?** Be ready to discuss GES guarantees (Chickering 2002: optimal in the limit of data) vs computational cost.
- **Why does SoftPriorGES consistently beat SoftPriorNOTEARS?** The vanishing-gradient answer (`exp(-αw²)` penalises |w|<1 but flat for |w|>1) — also the discrete penalty avoids interfering with the acyclicity constraint.
- **What exactly does `prior_scale` control?** How would you help a practitioner choose it without a validation set?
- **Why BIC and not AIC or a fully Bayesian marginal likelihood?**

## Experimental Design

- **Why 5, 10, 15, 20 nodes?** Why not 50 or 100? What would you expect to happen at larger scales?
- **Why these specific SNR values (clean, 4, 2, 1, 0.5)?** How do they map to real data quality?
- **Why 10 seeds?** Why not 100? How would you justify the computational budget trade-off?

## Null Results (expect at least one question here)

- **You report 7 null results. Why include them at all?** The answer is good (honest science, future researchers avoid dead ends) — make it confidently.
- **The search order +0.086 claim was corrected. How did that happen?** (3 seeds → noise) — frame as a positive: power analysis caught it before submission.
- **The bootstrap confidence collapsed oriF1 by −94%. Could you salvage it with a different base algorithm instead of PC?**

## Latent Confounders (the novel positive finding)

- **Why only linear-Gaussian for the confounded data?** What would you expect with nonlinear confounders?
- **Why pure-root latents only?** Real confounding often involves latents that are causes of some observed and effects of others (i.e., not pure roots). How would those behave?
- **Why does SoftPriorGES still beat baselines at n_latent=4?** The soft prior acts as a regulariser — it's interesting and worth emphasising.
- **Why is this your only violated-assumption finding?** What assumptions (faithfulness, Markov, causal sufficiency, etc.) remain untested?

## Two-Stage Hybrid

- **The improvement was modest (+0.02 oriF1). Why not push this further?** What would a more principled integration look like?
- **Could the skeleton mask be learned differently (e.g., via PC instead of GES)?**

## Real Data

- **Sachs adjF1 = 0.48 is substantially lower than synthetic. What does this tell you about the method's practical value?**
- **How would you apply this to a new domain where no consensus ground truth exists?**

## Big Picture

- **One-sentence summary: what is the single most important takeaway from your thesis?**
- **What would you do differently if you started again?**
- **What is the most important open problem this thesis leaves unsolved?**
- **How does this relate to the Meek (1995) rules for incorporating background knowledge?** (They're hard constraints; yours are soft — what's the cost/benefit trade-off?)

## Survival Tips

- For the +0.086 correction: **own it proactively.** "We caught a false positive by running proper power analysis — the corrected result is zero, which itself is informative."
- For the 7 null results: **frame as a strength.** "The null results converge on the same conclusion: the additive penalty mechanism drives the advantage, not search heuristics or data-driven weighting."
- For latent confounders: **this is your best new finding** — make sure you can explain *why* it's monotonic and *why* SoftPriorGES still wins.
