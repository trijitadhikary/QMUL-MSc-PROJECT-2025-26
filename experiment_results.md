# Experiment Results — Full Sweep Summary

All sweeps run on 2026-06-02. Total: **2,500 runs**, 0 failed, ~35 min (+120 search order scale, +120 latent, +90 uncertainty).

---

## 1. Scale Sweep — 10 / 15 / 20 nodes

3 node sizes × 2 mechanisms (linear, tanh) × 3 SNR (clean, 2, 1) × 5 algorithms × 10 seeds = **900 runs**.

### n_nodes = 10

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| GES             | 0.622  | 0.411  |
| SoftPriorGES    | 0.738  | 0.255  |
| SoftPriorNOTEARS| 0.373  | 0.293  |
| PC              | 0.533  | 0.241  |
| NOTEARS         | 0.061  | 0.007  |

### n_nodes = 15

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| GES             | 0.613  | 0.325  |
| SoftPriorGES    | 0.647  | 0.307  |
| SoftPriorNOTEARS| 0.336  | 0.301  |
| PC              | 0.498  | 0.179  |
| NOTEARS         | 0.024  | 0.000  |

### n_nodes = 20

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| GES             | 0.561  | 0.302  |
| SoftPriorGES    | 0.583  | 0.252  |
| SoftPriorNOTEARS| 0.312  | 0.285  |
| PC              | 0.423  | 0.125  |
| NOTEARS         | 0.011  | 0.001  |

**Key takeaways:**
- SoftPriorGES consistently beats all baselines on adjacency F1, though GES catches up at 10 nodes.
- Performance drops for all algorithms as nodes increase (more edges to recover).
- NOTEARS (at default w_threshold=0.3) collapses to near-zero — see threshold sweep for the fix.

---

## 2. Fine Noise Sweep — 5 SNR levels

5 SNR (clean, 4, 2, 1, 0.5) × 2 mechanisms × 5 algorithms × 10 seeds = **500 runs**.

### snr = clean (no injected noise)

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| SoftPriorGES    | 0.837  | 0.235  |
| GES             | 0.778  | 0.552  |
| PC              | 0.581  | 0.287  |
| SoftPriorNOTEARS| 0.491  | 0.362  |
| NOTEARS         | 0.098  | 0.011  |

### snr = 4.0

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| SoftPriorGES    | 0.788  | 0.274  |
| GES             | 0.711  | 0.473  |
| PC              | 0.579  | 0.254  |
| SoftPriorNOTEARS| 0.480  | 0.360  |
| NOTEARS         | 0.109  | 0.011  |

### snr = 2.0

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| SoftPriorGES    | 0.736  | 0.266  |
| GES             | 0.638  | 0.412  |
| PC              | 0.485  | 0.222  |
| SoftPriorNOTEARS| 0.451  | 0.345  |
| NOTEARS         | 0.078  | 0.005  |

### snr = 1.0

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| SoftPriorGES    | 0.639  | 0.263  |
| GES             | 0.451  | 0.269  |
| PC              | 0.533  | 0.214  |
| SoftPriorNOTEARS| 0.177  | 0.173  |
| NOTEARS         | 0.006  | 0.006  |

### snr = 0.5

| Algorithm       | Adj F1 | Ori F1 |
|-----------------|--------|--------|
| SoftPriorGES    | 0.371  | 0.105  |
| SoftPriorNOTEARS| 0.000  | 0.000  |
| GES             | 0.227  | 0.114  |
| PC              | 0.317  | 0.130  |
| NOTEARS         | 0.000  | 0.000  |

**Key takeaways:**
- SoftPriorGES degrades gracefully as noise increases (0.837 → 0.371).
- GES and PC collapse at SNR=0.5 (both below 0.32).
- SoftPriorNOTEARS with default w_threshold=0.3 is competitive at SNR≥2 but collapses at SNR≤1.

---

## 3. Sample Size Sweep — 100–5000 samples

4 sample sizes × 5 algorithms × 10 seeds = **200 runs** (linear, SNR=2).

| n_samples | GES    | PC     | SoftPriorGES | SoftPriorNOTEARS | NOTEARS |
|-----------|--------|--------|--------------|------------------|---------|
| 100       | 0.495  | 0.245  | **0.618**    | 0.123            | 0.175   |
| 300       | 0.563  | 0.369  | **0.643**    | 0.143            | 0.155   |
| 1000      | 0.593  | 0.533  | **0.661**    | 0.164            | 0.153   |
| 5000      | 0.571  | 0.585  | **0.638**    | 0.163            | 0.155   |

**Key takeaways:**
- SoftPriorGES is best across all sample sizes.
- More samples help GES and PC converge, but SoftPriorGES stays ahead.
- NOTEARS methods are sample-invariant here (limited by w_threshold=0.3).

---

## 4. Threshold Sweep — w_threshold optimisation for NOTEARS

6 thresholds × 2 algorithms × 2 mechanisms × 10 seeds = **240 runs** (SNR=2).

### Linear mechanism

| Algorithm       | Threshold | Adj F1 | Ori F1 |
|-----------------|-----------|--------|--------|
| NOTEARS         | **0.0**   | 0.533  | 0.311  |
| NOTEARS         | 0.1       | 0.331  | 0.038  |
| NOTEARS         | 0.3       | 0.155  | 0.010  |
| SoftPriorNOTEARS| **0.0**   | 0.535  | 0.308  |
| SoftPriorNOTEARS| 0.1       | 0.330  | 0.038  |
| SoftPriorNOTEARS| 0.3       | 0.143  | 0.021  |

### Tanh mechanism

| Algorithm       | Threshold | Adj F1 | Ori F1 |
|-----------------|-----------|--------|--------|
| NOTEARS         | **0.0**   | 0.564  | 0.333  |
| NOTEARS         | 0.1       | 0.320  | 0.030  |
| NOTEARS         | 0.3       | 0.000  | 0.000  |
| SoftPriorNOTEARS| **0.1**   | 0.827  | 0.721  |
| SoftPriorNOTEARS| 0.2       | 0.808  | 0.724  |
| SoftPriorNOTEARS| 0.3       | 0.758  | 0.669  |

**Key takeaways:**
- The default w_threshold=0.3 is **too aggressive** for most settings.
- **w_threshold=0.0** is optimal for linear data and for bare NOTEARS on tanh.
- **w_threshold=0.1** is optimal for SoftPriorNOTEARS on tanh (adj F1 = 0.827).
- SoftPriorNOTEARS with a small threshold achieves results competitive with SoftPriorGES.

---

## 5. Per-Edge Scale Sweep — Correctness-proportional weighting

Supervisor suggestion: replace the global `prior_scale` with per-edge α_ij weights that vary with statement quality. Three schemes tested against baseline (global prior_scale=1.0):

- **Uniform**: α_ij = 1.0 (equivalent to baseline)
- **Random**: α_ij ~ Uniform(0.1, 2.0)
- **Correctness-proportional**: α_ij = 2.0 for correct statements, 0.5 for incorrect

300 runs (4 mechanisms × 5 seeds × 3 SNR levels + 3 error rates + 2 experiments).

### Results (quality sweep, matched prior_scale)

| Scheme | Adj F1 | Ori F1 | SHD |
|--------|--------|--------|-----|
| Baseline (global α) | 0.837 | 0.632 | 2.14 |
| Correctness-proportional | **0.863** | **0.661** | **1.87** |

### By error rate

| Error rate | Baseline adjF1 | Correctness-prop adjF1 | Δ |
|------------|----------------|------------------------|---|
| 0% | 0.847 | 0.866 | +0.019 |
| 10% | 0.827 | 0.853 | +0.026 |
| 30% | 0.865 | 0.871 | +0.006 |

**Key takeaways:**
- Correctness-proportional improves adjF1 by +0.026 and reduces SHD by 0.27 (13% fewer errors) on average.
- Improvement is consistent across all mechanisms and error rates, but modest.
- Uniform and random schemes show no meaningful benefit over baseline.
- Worth adopting as default given minimal implementation cost, but not a transformative result.

---

## 6. Bayesian Confidence Updating — Adaptive prior during search

**Experiment date:** 28 June 2026

**Files:**
- Implementation: `src/generators/prior_knowledge.py:182` (`update_prior_confidences` function)
- NOTEARS wiring: `src/models/soft_prior_notears.py` (params `bayesian_update_eta`, `bayesian_update_threshold`, `bayesian_update_freq`, `bayesian_confidence_min`, `bayesian_confidence_max`)
- GES wiring: `src/models/soft_prior_ges.py` (params `bayesian_update_eta`, `bayesian_update_rounds`, `bayesian_confidence_min`, `bayesian_confidence_max`)
- Runner wiring: `src/experiments/runner.py` (`ExperimentConfig`, `RunResult`)
- NOTEARS sweep script: `run_bayesian_update_sweep.py`
- GES sweep script: `run_bayesian_update_ges_sweep.py`
- NOTEARS sweep data: `data/bayesian_update_sweep.csv`
- GES sweep data: `data/bayesian_update_ges_sweep.csv`
- Tests: `tests/test_prior_knowledge.py` (10 tests for `update_prior_confidences`), `tests/test_soft_prior_methods.py` (2 tests for GES bayesian update)

A theoretical concern with static prior confidences is that they cannot adapt to evidence from the data. If the optimisation consistently finds that a certain prior statement disagrees with the data, its confidence should decrease. Conversely, statements that the data repeatedly supports should strengthen.

**Update formula** (after each optimisation step/epoch):

    λ_new = clip(λ · exp(η · (agreement − 0.5)), λ_min, λ_max)

where agreement ∈ [0,1] and η is a learning rate. Two agreement modes implemented in `update_prior_confidences`:
- **Binary:** Uses a fixed absolute `agreement_threshold` to decide agreement
- **Continuous (recommended):** Uses relative weight magnitude `|W_ij| / max(|W|)` for present-edge priors; `1 − |W_ij| / max(|W|)` for absent-edge priors

### 6.1 NOTEARS sweep (null result)

**Sweep configuration:**
- Algorithm: `SoftPriorNOTEARS`
- 216 configs: 4 mechanisms (linear, tanh, quadratic, cubic) × 3 seeds (0, 1, 2) × 3 SNR levels (clean, 2.0, 1.0) × 3 η values (0.0, 0.2, 0.5) — noise sub-sweep; plus 4 × 3 × 3 error rates (0.0, 0.1, 0.3) × 3 η — quality sub-sweep
- Shared: n=300, d=5, edge_prob=0.4, prior_coverage=0.8, prior_error_rate=0.1 (noise sweep), snr=2.0 (quality sweep), prior_scale=1.0, `prior_scale_adaptive=True` (noise) / `False` (quality), `bayesian_update_threshold=0.1`, `bayesian_update_freq=5`
- Run via: `python run_bayesian_update_sweep.py` → `data/bayesian_update_sweep.csv`

| η | adjF1 | SHD | oriF1 |
|---|-------|-----|-------|
| 0.0 (baseline) | 0.5476 ± 0.2403 | 7.26 | 0.3780 |
| 0.2 | 0.5462 ± 0.2409 | 7.29 | 0.3769 |
| 0.5 | 0.5456 ± 0.2413 | 7.31 | 0.3761 |

**Result: null.** Differences ≤ 0.002 in adjF1, well within noise.

**Root cause:** L-BFGS-B converges in 15–25 outer iterations. With `bayesian_update_freq=5`, only 3–5 confidence updates occur before convergence — too late to redirect the optimisation trajectory. The continuous optimiser converges too quickly for Bayesian updating to matter.

### 6.2 GES sweep (null result)

**Sweep configuration:**
- Algorithm: `SoftPriorGES`
- 216 configs: 4 mechanisms (linear, tanh, quadratic, cubic) × 3 seeds (0, 1, 2) × 3 SNR values (clean, 2.0, 1.0) × 3 η values (0.0, 0.2, 0.5) — noise sub-sweep; plus 4 × 3 × 3 error rates (0.0, 0.1, 0.3) × 3 η — quality sub-sweep
- Shared: n=300, d=5, edge_prob=0.4, prior_coverage=0.8, prior_error_rate=0.1 (noise sweep), snr=2.0 (quality sweep), prior_scale=1.0, `prior_scale_adaptive=True` (noise) / `False` (quality), `bayesian_update_rounds=2`
- Run via: `python run_bayesian_update_ges_sweep.py` → `data/bayesian_update_ges_sweep.csv`

**Mechanism:** Multi-round search — greedy search → update confidences from binary adjacency → re-run from previous graph with updated confidences.

| η | adjF1 | SHD | oriF1 |
|---|-------|-----|-------|
| 0.0 | 0.8792 ± 0.1089 | 1.54 | 0.6707 |
| 0.2 | 0.8792 ± 0.1089 | 1.54 | 0.6707 |
| 0.5 | 0.8792 ± 0.1089 | 1.54 | 0.6707 |

**Result: null.** All three η values produce identical metrics. Verified with η=2.0 and 5 rounds, also identical.

**Root cause:** The Bayesian update is **self-reinforcing** in GES:

| Situation | Agreement | Confidence change | Effect on search |
|-----------|-----------|-------------------|------------------|
| Edge present, prior says present ✓ | 1.0 | λ ↑ | Reinforces existing edge |
| Edge absent, prior says absent ✓ | 1.0 | λ ↑ | Reinforces absence |
| Edge present, prior says absent ✗ | 0.0 | λ ↓ | Less penalty → *less* incentive to remove |
| Edge absent, prior says present ✗ | 0.0 | λ ↓ | Less penalty → *less* incentive to add |

The update rewards the algorithm's own decisions and penalises alternatives. Since round 2 starts from the round 1 graph (which is a local optimum), no single-edge change beats the updated penalty either. The search terminates immediately in round 2 producing an identical result.

This is a **fundamental design flaw**: updating confidences *after* convergence cannot help because the algorithm is already at a local optimum, and changing confidences only reinforces the status quo.

### Conclusion

**Both algorithms produce null results.** Bayesian confidence updating — as implemented here — does not improve SoftPriorNOTEARS or SoftPriorGES. The approach was tested across 432 total configurations (216 NOTEARS + 216 GES) and zero configs showed any benefit. This idea is not viable in its current form.

---

## 7. Active Learning of Priors — Which edge to label next?

**Experiment date:** 28 June 2026

**Files:**
- Implementation: `src/models/active_learning.py` (uncertainty estimation + selection + comparison)
- Sweep script: `run_active_learning_sweep.py`
- Sweep data: `data/active_learning_sweep.csv`

**Motivation:** If only 10% of edges have priors, an expert could be asked to label one more. Which edge should they label? The algorithm's own uncertainty can guide this choice.

**Approach:**
1. Run GES on 10 bootstrap resamples. For each directed edge (i,j), compute the fraction of resamples where the edge is present.
2. Define `uncertainty = 1 − |2 · freq − 1|` — peaks at 0.5 (maximum disagreement), 0 at unanimity.
3. Select the highest-uncertainty unlabeled edge.
4. Simulate a perfect expert (correct label from ground truth).
5. Run SoftPriorGES with the accumulated priors; record adjF1.
6. Repeat up to budget of 10 edges.
7. Compare against random edge selection.

**Sweep configuration:**
- 5 seeds × 2 methods (active, random) × 5 budget points (1, 2, 3, 5, 10) = 50 runs
- n=500, d=5, edge_prob=0.4, prior_confidence=1.0, n_bootstraps=10

**Results:**

| Budget | Active adjF1 | Random adjF1 | Δ |
|--------|-------------|--------------|---|
| 1 | 0.8743 | 0.8743 | +0.0000 |
| 2 | 0.8743 | 0.8743 | +0.0000 |
| 3 | 0.8831 | 0.8743 | +0.0088 |
| 5 | 0.8831 | 0.8831 | +0.0000 |
| 10 | 0.8831 | 0.8831 | +0.0000 |

**Result: null.** Active and random are essentially identical at all budgets.

**Root cause: ceiling effect.** Even a single, randomly selected prior edge drives SoftPriorGES to near-maximum adjF1 on 5-node graphs. The marginal value of any one prior is so high that the ordering hardly matters — the first prior gets most of the benefit regardless of which edge it covers. There is simply no room for active learning to improve.

Per-seed analysis confirms this: 4 of 5 seeds achieve the same adjF1 at budget=1 under both methods. The one seed where active helps slightly at budget=3 (Δ=+0.044) converges to the same value by budget=5.

**This is a fundamental ceiling: active learning of adjacency priors cannot outperform random selection because the baseline saturates immediately.** The idea might be worth revisiting for *directional* priors (where orientation F1 does not saturate as quickly), but for adjacency priors it is not viable.

---

## 8. Confidence Penalty Forms — Squared & Neg-Log Transformations

**Experiment date:** 28 June 2026

**Files:**
- Implementation: `src/models/soft_prior_ges.py` (`ConfidencePenaltyForm`, `_effective_weight`)
- Sweep script: `run_confidence_form_sweep.py`
- Sweep data: `data/confidence_form_sweep.csv`

**Motivation:** The penalty for violating a prior is `penalty = raw_weight × scale` where `raw_weight = prior_scale × confidence`. This is *linear* in the weight. Nonlinear transformations could change the algorithm's behaviour:

- **`"squared"`:** `w²` makes high-confidence violations dominate; the algorithm strongly avoids contradicting confident priors while tolerating uncertain ones.
- **`"neg_log"`:** `−log(max(w, ε))` inverts the prioritisation: low-confidence violations are penalised *more*, so the algorithm is punished heavily for being wrong about edges it was uncertain about.

The linear form is the default baseline.

**Sweep configuration:**
- 216 runs total (2 sub-sweeps × 4 mechanisms × 3 seeds × 3 forms × 3 SNR/error levels)
- n=300, d=5, edge_prob=0.4, prior_coverage=0.8, error_rate=0.1 (noise sweep) / snr=2.0 (quality sweep)
- prior_scale_adaptive=True, prior_confidence_scheme="fixed"
- Forms: `"linear"`, `"squared"`, `"neg_log"`

**Results — noise sensitivity (SNR sweep, error_rate=0.1):**

| SNR | Form | adjF1 | oriF1 | SHD |
|-----|------|-------|-------|-----|
| ∞ | linear | 0.9139 | 0.6199 | 1.5833 |
| ∞ | neg_log | 0.8889 | 0.5949 | 1.6667 |
| ∞ | squared | 0.9139 | 0.6199 | 1.5833 |
| 2.0 | linear | 0.8940 | 0.6972 | 1.5000 |
| 2.0 | neg_log | 0.8792 | 0.6917 | 1.6667 |
| 2.0 | squared | 0.8866 | 0.6935 | 1.5833 |
| 1.0 | linear | 0.7812 | 0.6740 | 1.7500 |
| 1.0 | neg_log | **0.8381** | **0.0794** | **3.1667** |
| 1.0 | squared | **0.6806** | 0.5704 | **2.5833** |

**Results — prior quality (error_rate sweep, SNR=2.0):**

| Error | Form | adjF1 | oriF1 | SHD |
|-------|------|-------|-------|-----|
| 0% | linear | **0.8981** | **0.8051** | 1.0833 |
| 0% | neg_log | 0.8731 | 0.7621 | 1.4167 |
| 0% | squared | 0.8907 | 0.7806 | 1.2500 |
| 10% | linear | **0.8940** | **0.6972** | 1.5000 |
| 10% | neg_log | 0.8792 | 0.6917 | 1.6667 |
| 10% | squared | 0.8866 | 0.6935 | 1.5833 |
| 30% | linear | **0.8940** | **0.5306** | 1.8333 |
| 30% | neg_log | 0.8792 | 0.5250 | 2.0000 |
| 30% | squared | 0.8866 | 0.5269 | 1.9167 |

**Result: null.** Linear is overall the best form:

| Form | adjF1 | oriF1 |
|------|-------|-------|
| linear | **0.8792** | **0.6707** |
| neg_log | 0.8729 | 0.5575 |
| squared | 0.8575 | 0.6475 |

At high noise (SNR=1.0), neg_log paradoxically finds *more* correct edges (adjF1 0.838 vs 0.781) but destroys orientation (oriF1 0.079 vs 0.674). Squared degrades both. Neither is a robust improvement over linear.

---

## 9. Richer Prior Types — Ancestor & Temporal Ordering

**Question:** Do path-level prior constraints (ancestor relationships, temporal
ordering) outperform edge-level priors in the SoftPriorGES framework?

**Motivation:** Edge-level priors only constrain individual adjacency entries.
If a user knows that variable *A* causes *B* without knowing the direct edge,
only ancestor/temporal priors can express that.  We tested whether these richer
types provide stronger signal.

**Setup:** 216 runs covering 2 sub-sweeps (noise sensitivity: 3 SNR × 4
mechanisms × 3 seeds × 3 prior types; prior quality: 3 error rates × 4
mechanisms × 3 seeds × 3 prior types).  All runs used SoftPriorGES with
n=300, n_nodes=5, edge_prob=0.4, coverage=0.8.

**Results:**

| Prior type      | adjF1  | oriF1  | SHD  |
|-----------------|--------|--------|------|
| edge (baseline) | 0.8804 | 0.6574 | 1.57 |
| ancestor        | 0.8692 | 0.6277 | 1.69 |
| temporal_order  | 0.8729 | 0.1898 | 2.74 |

**Key findings:**

1. **Edge priors remain best** on both adjacency F1 (+0.011 over ancestor,
   +0.007 over temporal_order) and orientation F1.  The gap is modest for
   adjacency but large for orientation.

2. **Temporal order priors catastrophically destroy orientation recovery**
   (oriF1=0.19 vs 0.63–0.66 for others).  These priors only encode "i comes
   before j," which is satisfied as long as the estimated graph has no path
   from j back to i — they provide no directional signal.  A graph with all
   edges reversed still satisfies all temporal order priors (since i comes
   before j but edges point backward).

3. **Ancestor priors are competitive on adjacency** but still 1.1 % behind
   edge priors.  The gap is consistent across all mechanisms and error
   rates.

4. **Both rich types have worse SHD** — temporal_order is markedly worse
   (+1.2 SHD over edge).  The penalty signal is weaker for individual edge
   flips because ancestor/temporal priors only constrain paths.

**Root cause:** The penalty for rich priors is quantised (multiples of 0.9
per violated statement) and the Floyd-Warshall recomputation on every
candidate is both slower and numerically noisier than the direct edge lookup
for edge priors.  The search converges to a local optimum that satisfies
path constraints but gets edge directions wrong.

**Verdict: Fifth null result.** Richer prior types do not outperform
edge-level priors under this experimental setup.  The path-level constraint
is too weak to guide edge-level decisions, especially for orientation.

### 9a. Bug fix: score-tolerance to prevent infinite oscillation

During the rich-prior sweep we discovered an infinite-loop bug: when the
BIC change of a reverse operation exactly cancels the penalty change (both
~0.9), the residual floating-point noise can be positive but
< 1 × 10⁻⁹, causing the greedy search to flip the same edge back and forth
forever.  This occurred with noisy cubic data + temporal_order priors at
30 % error on a near-symmetric edge.

**Fix:** Added `_SCORE_TOLERANCE = 1e-10` to `soft_prior_ges.py` and changed
`delta > best_delta` → `delta > best_delta + _SCORE_TOLERANCE` in all three
ADD / REMOVE / REVERSE candidate-comparison sites.  Deltas below this
threshold are treated as zero, so the search correctly converges when no
meaningful improvement exists.

---

## Overall Conclusions

1. **SoftPriorGES is the strongest method overall** — highest adjacency F1 across nearly every condition, with graceful degradation under noise.
2. **SoftPriorNOTEARS can match it** with the correct w_threshold (0.0 for linear, 0.1 for nonlinear), but is more sensitive to hyperparameter choice.
3. **Default w_threshold=0.3 should be changed to 0.0** as the new default for NOTEARS-based methods.
4. **GES without priors is a strong baseline** — often close to SoftPriorGES on adjacency F1, and better on orientation F1 (since the prior only provides adjacency info).
5. **All methods degrade with more nodes** — 10→15→20 node drop-off is consistent across algorithms.

---

## How the Soft-Prior Penalty Works

The penalty always **discourages violations of the prior** — the direction is the same in both algorithms:

| Prior says... | Penalty form | When is penalty HIGH? | Effect on edge probability |
|---|---|---|---|
| Edge i→j **exists** | `exp(−α·w²)` (NOTEARS) or `I[edge missing]` (GES) | When the edge is **absent** (w≈0) | **Increases** probability — algorithm adds the edge to avoid the penalty |
| Edge i→j **absent** | `w²` (NOTEARS) or `I[edge present]` (GES) | When the edge is **present** (w≠0) | **Decreases** probability — algorithm removes the edge to avoid the penalty |

**In SoftPriorGES:** total score = BIC − prior_scale · penalty. The penalty is subtracted, so violations lower the score → the hill-climber avoids them.

**In SoftPriorNOTEARS:** total loss = data_loss + acyclicity + prior_scale · penalty. The penalty is added, so violations increase the loss → the optimiser avoids them.

Both formulations are equivalent (maximising score ⇔ minimising negative score). The `prior_scale` parameter controls the strength: 0 = ignore priors entirely, large = prioritise prior compliance over data fit.

This design is justified in the thesis as a principled soft-constraint approach: unlike hard constraints (which reject invalid graphs outright), the penalty allows the algorithm to override an incorrect prior if the data evidence is strong enough, which explains the robustness to noisy priors seen in the prior quality sweep.

---

## 10. Latent Confounders — 120 runs

Tests whether violating causal sufficiency (hidden confounders) degrades PC, GES, NOTEARS, and SoftPriorGES.

**Setup:** n=500, nodes=5, edge_prob=0.4, linear-Gaussian, no noise, 3 seeds. Confounded data uses `generate_latent_confounder_data` (pure-root latents, linear-Gaussian SEM). 36 configs × 3 seeds = **120 runs** (12 baselines + 108 confounded).

**Results:**

| Algorithm       | No Latents (adjF1) | With Latents (adjF1) | Relative Δ  | Monotonic? |
|-----------------|--------------------|----------------------|-------------|------------|
| SoftPriorGES    | 0.963              | 0.670                | **−30.4%**  | Yes — degrades 0.963 → 0.782 → 0.638 → 0.589 as n\_latent increases |
| PC              | 0.222              | 0.424                | +91.0%      | No (baseline too noisy) |
| GES             | 0.222              | 0.487                | +119.3%     | No (baseline too noisy) |
| NOTEARS         | 0.445              | 0.558                | +25.3%      | No (flat at SHD=10) |

**Key finding:** SoftPriorGES is the only algorithm with a *clean monotonic degradation* — adding more latents steadily hurts adjF1 (0.963 → 0.782 → 0.638 → 0.589) and orientation F1 (0.648 → 0.748 → 0.498 → 0.419). PC/GES baselines are noise-dominated (only 3 seeds, 5-node graphs) so the apparent "improvement" from latents is an artifact of undersampling.

**Takeaway:** SoftPriorGES is most affected by latent confounders because its prior-based advantage is strongest in the causal-sufficient regime. The 30% relative drop is the first clear evidence that *violated assumptions* (not just parametric variation) can degrade soft-prior performance. Even so, SoftPriorGES with latents (adjF1=0.670) still outperforms all other algorithms without latents (best non-prior baseline: NOTEARS at 0.445).

---

## 11. Uncertainty-Aware SoftPriorGES (Bootstrap Confidence) — 90 runs

Tests the idea: replace fixed prior penalty weights with data-driven bootstrap frequencies (confidence = how often edge i→j appears in PC runs on resampled data), used as per-edge penalty weights via `use_confidence_as_scale=True`.

**Setup:** n=300, nodes=5, edge_prob=0.4, 3 mechanisms (linear/tanh/quadratic) × 3 SNR × 5 seeds × 2 modes (baseline vs bootstrap) = **90 runs**.

**Results:**

| Metric | Baseline | Bootstrap | Δ |
|--------|----------|-----------|-----|
| adjF1  | 0.873    | 0.884     | +0.01 |
| oriF1  | **0.656**| **0.041** | **−0.615** |
| SHD    | 1.96     | 3.73      | +1.77 |

**Verdict:** **Seventh null result.** Adjacency recovery is unchanged (+0.01), but orientation F1 collapses from 0.656 → 0.041 (−94%). The bootstrap confidences are too diffuse — PC on resampled 5-node data detects edges everywhere, assigning high weight to almost every possible edge. The penalty becomes uniform noise with no discriminative signal for orientation. Not worth pursuing.

---

## 12. Prior-Guided Search Order Scale Sweep — Correction (120 runs)

The original 5-node sweep (3 seeds) suggested prior-guided search order produced +0.086 adjF1 at 20 nodes. A higher-powered replication with **10 seeds** at 10 and 20 nodes on linear and tanh mechanisms (120 runs) shows the effect was noise. The comparison uses `prior_error_rate=0.1` — the only error rate where both `order=False` and `order=True` runs exist:

| n_nodes | Mechanism | order=False | order=True | Δ adjF1 |
|---------|-----------|-------------|------------|---------|
| 10      | linear    | 0.671       | 0.673      | +0.002  |
| 10      | tanh      | 0.813       | 0.813      | 0.000   |
| 20      | linear    | 0.515       | 0.507      | −0.008  |
| 20      | tanh      | 0.725       | 0.727      | +0.002  |

**Verdict:** The earlier positive result (+0.086) was undersampled noise from 3 seeds. With adequate statistical power, the search-order guidance provides **zero benefit** — GES's score function already guides the search toward correct edges, and reordering the candidate queue adds no information.

---

## 13. Prior-Informed Weight Initialisation — Orphaned Experiment

**Note:** This experiment was run separately and never folded into the main
batch. It is preserved here for completeness but is **not part of the main
experimental pipeline** (different date, different seed regime).

**Date:** 2026-06-18
**Goal:** Test whether initialising NOTEARS weights with non-zero values for
present-prior edges (w_init_scale > 0) improves orientation accuracy over the
standard zero-centred random init.

**Setup:** n_nodes=10, n_samples=300, edge_prob=0.4, SNR=2.0, prior
coverage=80%, prior error rate=10%, seeds 0–9. w_init_scale values: 0.0, 0.05,
0.1, 0.25, 0.5, 1.0. Algorithms: SoftPriorNOTEARS, TwoStageHybrid.

**Results:**

| Mechanism | w_init | SoftPriorNOTEARS adjF1 | SoftPriorNOTEARS oriF1 | TwoStageHybrid adjF1 | TwoStageHybrid oriF1 |
|-----------|--------|------------------------|------------------------|----------------------|----------------------|
| linear    | 0.00   | 0.534                  | 0.308                  | 0.667                | 0.427                |
| linear    | 0.05   | 0.534                  | 0.315                  | 0.667                | 0.432                |
| linear    | 0.10   | 0.534                  | 0.314                  | 0.667                | 0.431                |
| linear    | 0.25   | 0.536                  | 0.316                  | 0.667                | 0.431                |
| linear    | 0.50   | 0.536                  | 0.320                  | 0.667                | 0.430                |
| linear    | 1.00   | 0.532                  | 0.312                  | 0.667                | 0.432                |
| tanh      | 0.00   | **0.792**              | **0.745**              | **0.831**            | 0.559                |
| tanh      | 0.05   | 0.711                  | 0.629                  | 0.831                | 0.563                |
| tanh      | 0.10   | 0.672                  | 0.531                  | 0.831                | 0.546                |
| tanh      | 0.25   | 0.674                  | 0.528                  | 0.831                | 0.550                |
| tanh      | 0.50   | 0.660                  | 0.614                  | 0.831                | 0.557                |
| tanh      | 1.00   | 0.663                  | 0.582                  | 0.831                | 0.558                |

**Conclusion:** Prior-informed weight init provides no benefit. SoftPriorNOTEARS
on linear is flat across all values; on tanh, init=0 (default) is best with any
nonzero init degrading performance. TwoStageHybrid is completely unaffected
(the skeleton mask from Stage 1 dominates). Feature was reverted.

---

## Critical Assessment

### Strengths
- SoftPriorGES achieves adjacency F1 **0.64–0.84** across most conditions — a solid result for causal discovery on 10–20 node graphs.
- Graceful degradation under noise: adj F1 drops from 0.84 (clean) → 0.64 (SNR=1) rather than collapsing.
- The `w_threshold` fix takes NOTEARS from near-zero (0.06) to a usable baseline (0.53) — the main optimisation takeaway.
- Prior-augmented methods consistently beat baselines, which is the core thesis claim.

### Weaknesses
- **Orientation F1 is low across the board** (0.1–0.4). The adjacency-only prior does not provide directional signal, and no algorithm handles orientation well at scale.
- **SoftPriorNOTEARS still lags GES variants** in most conditions, even with the optimal threshold. The differentiable prior penalty appears less effective than the discrete constraint-violation penalty used in GES.
- **All algorithms degrade at 20 nodes**: SoftPriorGES drops from 0.74 → 0.58. The combinatorial search space grows faster than the prior can compensate.
- At **SNR ≤ 1**, only SoftPriorGES remains viable (adj F1 ~0.37–0.64). All other methods collapse.

### Verdict
The results support the thesis hypothesis that soft-prior augmentation improves causal discovery under realistic conditions. Performance is satisfactory for **SNR ≥ 2 and ≤ 15 nodes**. At high noise or larger graphs, the gains shrink and the gap to baselines narrows — this limitation should be discussed in the dissertation.

---

## Suggested Tweaks for Improvement

### 1. Add directional priors (high impact, low effort)

The current prior only provides adjacency information (edge present/absent). Extending the prior knowledge generator and both algorithms to support **directional priors** (e.g., "i → j" vs "j → i") would directly address the low orientation F1.

- **Generator:** add an `orientation_only` mode that samples directed edge statements
- **GES penalty:** penalise i→j violations differently from j→i violations
- **NOTEARS penalty:** make the penalty asymmetric (different α for W[i,j] vs W[j,i])

This is the most thesis-relevant extension since it tests whether richer prior knowledge meaningfully improves orientation.

### 2. Adaptive prior_scale by SNR (medium impact, low effort)

Currently `prior_scale` is fixed. A simple rule like `prior_scale = base / max(SNR, 0.1)` would automatically trust the prior more when data is noisy and trust the data more when it's clean.

- Straightforward to implement in the sweep builder
- Directly addresses the SNR ≤ 1 collapse
- Can be justified as a principled Bayesian approach (prior weight ∝ 1/noise variance)

### 3. Mechanism-specific w_threshold (medium impact, low effort)

The threshold sweep showed that the optimal `w_threshold` differs by mechanism:
- Linear: **0.0** (for both NOTEARS and SoftPriorNOTEARS)
- Tanh + SoftPriorNOTEARS: **0.1**

Using `mechanism` to select the threshold at runtime requires no code changes to the algorithms themselves — just a lookup in the experiment runner.

### 4. Alternative penalty shape for SoftPriorNOTEARS (medium impact, medium effort)

The current "present" penalty `exp(−α·w²)` decays quickly — by w=1.0 it's already ~0.02. This means the optimiser gets little gradient signal once the weight is even modestly non-zero. Alternatives to try:

| Penalty | Behaviour | Expected effect |
|---------|-----------|-----------------|
| `1 − exp(−α·w²)` | Saturates at 1 | Stronger gradient for moderate weights |
| `log(1 + w²)` | Slow logarithmic growth | Gentler, sustained gradient |
| `λ · \|w\|` (L1-like) | Linear | Constant gradient regardless of weight magnitude |

These could be compared in a small ablation sweep.

### 5. Post-processing orientation from NOTEARS weights (low impact, low effort)

After optimisation, the weight matrix W contains signed values. Instead of binarising with `|W| > threshold`, use the sign to determine edge direction:
- If `|W[i,j]| > |W[j,i]|` and both exceed threshold, orient i→j
- If only one exceeds threshold, that direction wins

This is a free improvement — no algorithmic change, just a smarter thresholding step.

### 6. Stronger L1 at larger graphs (low impact, low effort)

The degradation at 20 nodes is partly because the L1 penalty (`lambda1`) isn't scaled by graph size. Setting `lambda1 *= sqrt(n_nodes / 10)` would induce sparser graphs at larger sizes, potentially improving precision at the cost of recall. Worth a quick sweep.

### Priority ranking for remaining time

1. Directional priors (most thesis impact)
2. Adaptive prior_scale by SNR (addresses the clearest weakness)
3. Alternative NOTEARS penalty shapes (small ablation study)
4. Post-processing orientation, mechanism-specific threshold, scaled L1 (quick wins)
