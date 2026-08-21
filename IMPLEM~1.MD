# How the Project Was Implemented — Step by Step

*Plain-language walkthrough of the build, grounded in the actual code. Useful for the viva "walk me through your implementation" question and for the video narration.*

---

## The one-sentence version

I built the measurement apparatus first, then the baselines, then my own algorithms — so that by the time I had something to prove, I already had a trustworthy way to test it.

---

## Step 1 — Build the data factory

**Why first:** you cannot evaluate a causal discovery algorithm without knowing the true answer. Real data doesn't come with a ground-truth graph, so I generate synthetic problems where I *do* know it.

**What I built** (`src/generators/`):

1. **Random DAG generation** — pick a random ordering of the variables, then add an edge between each ordered pair with probability `edge_prob` (0.4). The ordering guarantees acyclicity for free: edges only ever point "forwards", so a cycle is impossible by construction.
2. **Edge weights** — magnitudes drawn uniformly from [0.5, 2.0] with a random sign. Deliberately excluding near-zero weights, because an edge with weight 0.01 is indistinguishable from no edge, and would make the ground truth unfair.
3. **Data sampling** (`linear_gaussian.py`) — walk the variables in order; each one is a weighted sum of its parents plus Gaussian noise.
4. **Nonlinear variants** (`nonlinear_gaussian.py`) — same skeleton, but the parent contribution is passed through `tanh`, squared, or cubed. Three extra difficulty settings.
5. **Latent confounders** (`latent_confounders.py`) — added later; generates hidden common causes that influence several observed variables, then hides them. Used to test what happens when a core assumption is violated.
6. **Real data** (`real_data.py`) — loads the Sachs protein dataset with its consensus network, so there's one non-synthetic test.

---

## Step 2 — Build the noise injector

Take clean data and add controlled Gaussian noise. The control knob is signal-to-noise ratio:

> noise standard deviation = signal standard deviation ÷ SNR

Computed per variable, so every variable is degraded proportionally rather than the noisiest one dominating. SNR = 2 means signal is twice the noise; SNR = 0.5 means noise is twice the signal.

**Key point for the viva:** noise is added *after* generation. The causal structure is untouched — only what we observe is corrupted. That's what makes it measurement noise rather than a different causal model.

---

## Step 3 — Build the prior-knowledge generator

This simulates a domain expert (`prior_knowledge.py`).

1. Take the true graph and sample 80% of node pairs (`prior_coverage`).
2. For each, emit a statement: "edge i→j exists" or "edge i→j does not exist", with a confidence value (default 0.9).
3. **Deliberately corrupt a fraction** (`prior_error_rate`) by flipping the statement. 10% by default, swept up to 50%.

Step 3 is the whole experimental design in miniature: a controllable dial for *how wrong the expert is*.

---

## Step 4 — Build the metrics

Before any algorithm (`utils/metrics.py`): SHD, plus precision/recall/F1 at two levels — **adjacency** (did I find the edge?) and **orientation** (did I get its direction?).

**Why before the algorithms:** so no metric could ever be tuned, consciously or not, to flatter a result. Everything is scored by machinery that predates it.

---

## Step 5 — Wrap the baselines

- **PC** and **GES** — thin wrappers around `causallearn`, deliberately unmodified so they stay honest reference points.
- **NOTEARS** — written from scratch. Not for fun: my soft-prior version needs a penalty inserted *inside* the optimisation loss and its gradient, which can't be bolted onto an external package from outside. Sharing one code path means any difference between NOTEARS and SoftPriorNOTEARS is attributable to the penalty, not to two different implementations.

All three return the same `AlgorithmResult` type, so the runner can swap them freely.

---

## Step 6 — Build the proposed algorithms

**SoftPriorGES** (`soft_prior_ges.py`) — GES scores candidate graphs with BIC and greedily takes the best-scoring move. I subtract a penalty for every prior statement the candidate violates:

> score = BIC(G) − scale × Σ (confidence × violated?)

`violated?` is binary. Because the penalty is *subtracted from a score* rather than forbidding the move, a strong enough data fit can outvote a wrong prior. That single design decision is the source of the robustness result.

**SoftPriorNOTEARS** (`soft_prior_notears.py`) — same idea in continuous optimisation. Weights are real numbers, so the penalty must be differentiable: `exp(−α·w²)` for edges the prior expects (large when the weight is near zero, i.e. "you're missing an edge I expect"), and `w²` for edges it forbids (pushes the weight toward zero).

**TwoStageHybrid** — GES builds a skeleton, then SoftPriorNOTEARS orients it.

---

## Step 7 — Build the experiment runner

The piece that made scale possible (`experiments/runner.py`):

- **`ExperimentConfig`** — one dataclass with 43 fields describing an entire experiment: graph size, mechanism, SNR, algorithm, prior settings, seeds, hyperparameters.
- **`run_single(config)`** — executes one condition end-to-end: generate graph → sample data → inject noise → generate priors → run algorithm → score → return a row. Wrapped in error capture, so one crash records a failure row instead of killing a 500-run sweep.
- **`run_sweep(configs)`** — takes a list of configs, runs them, returns a pandas DataFrame, saves to CSV.
- **Sweep builders** — `build_noise_sweep()`, `build_prior_quality_sweep()`, `build_threshold_sweep()`, `build_density_sweep()` generate the config lists.

**Why this matters:** each of the 21 sweep scripts is short, because it only describes *what to vary*. Adding an experiment meant writing a handful of lines, not a new pipeline. That's why 4,400+ runs was feasible.

**Seeding:** one seed controls both graph generation and prior generation, so every algorithm in a condition faces byte-identical problems. Comparisons are paired, not just averaged.

---

## Step 8 — Test everything

232 tests (`tests/`), written alongside each module: generators produce valid DAGs, noise injection respects the requested SNR, metrics return known values on hand-built cases, algorithms return well-formed output, the runner assembles sweeps correctly.

**This is not box-ticking.** With thousands of runs, a silent bug in a generator or metric would quietly invalidate everything — and as it turned out, exactly that happened (Step 9).

---

## Step 9 — Find the bug that invalidated the first results

My prior penalty was **dead code**. In `_delta_prior_penalty`, the adjacency entry was modified *before* the penalty change was computed, so the "before" and "after" states were identical, the delta was always zero, and the prior had no effect on any run.

The results still looked plausible — which is what made it dangerous.

**How I caught it:** an ablation that should have changed the results didn't. Setting `prior_scale` to 10 gave the same numbers as ignoring the prior entirely. That can't happen if the mechanism is live.

**Fix:** save and restore the matrix entry around each penalty calculation. Then regenerate every affected result — files labelled `_fixed` are post-correction — and disclose it in Appendix A.6.

**The transferable lesson:** don't just check that results look reasonable; check that the thing you're studying is actually switched on, ideally with a test that fails when it isn't.

---

## Step 10 — Run the experiments and analyse

- 22 main sweeps + 15 ablation and robustness studies → 35 CSVs
- `analyze_csvs.py` → per-condition breakdowns
- `generate_figures.py` → the 10 publication figures
- `verify_claims.py` → recomputes headline numbers straight from the CSVs, so every figure in the thesis is checkable against raw data

---

## If asked "walk me through your implementation" — say this

> I built it in dependency order, measurement first. Data generators, then noise injection, then the prior simulator, then the evaluation metrics — all before any algorithm existed, so nothing could be tuned to flatter a result. Then the three baselines, with NOTEARS written from scratch because my extension needs to modify its objective from the inside. Then the two proposed methods, sharing that code path. Then a config-driven experiment runner, which is what made four thousand runs tractable — each sweep script just declares what to vary. Throughout, a test suite that reached 232 tests, and which is how I eventually caught that my prior penalty had been inactive in the first round of results.

---

## Quick module map

| Module | Job |
|---|---|
| `generators/linear_gaussian.py` | Random DAGs, linear SEM sampling, noise injection |
| `generators/nonlinear_gaussian.py` | tanh / quadratic / cubic mechanisms |
| `generators/prior_knowledge.py` | Simulated expert statements + error injection |
| `generators/latent_confounders.py` | Hidden common causes |
| `generators/real_data.py` | Sachs dataset + consensus graph |
| `models/pc.py`, `ges.py` | Unmodified baselines (causallearn) |
| `models/notears.py` | NOTEARS, from scratch |
| `models/soft_prior_ges.py` | **Proposed** — discrete violation penalty on BIC |
| `models/soft_prior_notears.py` | **Proposed** — differentiable penalty in the loss |
| `models/two_stage_hybrid.py` | **Proposed** — skeleton then orientation |
| `utils/metrics.py` | SHD, adjacency/orientation P/R/F1 |
| `experiments/runner.py` | Config, single run, sweeps |
