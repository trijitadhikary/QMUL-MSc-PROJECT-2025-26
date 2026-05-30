# Progress Report

**Project:** Improving Causal Discovery under Noisy Data and Partial Prior Knowledge
**Student:** Trijit Reet Adhikary
**Supervisor:** Dr Anthony Constantinou

---

## What's been done so far

### 1. Literature review & problem formalisation
Completed and submitted as the Project Definition document. The scope is locked in: continuous tabular data from SEMs, DAGs without latent confounders, and a soft-prior scoring framework that extends BIC with weighted penalty terms.

### 2. Full implementation (Python, ~3200 lines)

**Data generation:**
- Linear-Gaussian SEMs with configurable noise injection (both additive and measurement error, SNR-controlled)
- Nonlinear variants: tanh, sign-preserving quadratic, and cubic mechanisms
- Prior knowledge generator that samples edge-level statements from ground truth with controllable coverage, error rate, and confidence schemes (fixed, uniform random, tiered)

**Algorithms implemented:**
- PC and GES wrapped from causal-learn (Fisher-Z / BIC)
- NOTEARS linear from scratch (augmented Lagrangian with L1)
- **SoftPriorGES** and **SoftPriorNOTEARS** — the proposed methods. These add a penalty term to the scoring objective: `S_total = BIC(G|D) + prior_scale · Σ λ_ij · violation_penalty(G)`, where λ_ij reflects confidence in each prior statement. The GES variant penalises constraint violations discretely; the NOTEARS variant uses smooth attraction/repulsion terms on edge weights.

**Evaluation & experiment pipeline:**
- Structural metrics: SHD, adjacency precision/recall/F1, orientation precision/recall/F1
- Parameterised experiment runner with `build_noise_sweep()` and `build_prior_quality_sweep()`, outputs DataFrames for downstream analysis
- **102 tests, all passing**

### 3. Initial experimental results

Ran two sweeps on 5-node DAGs (300 samples, 5 seeds per condition):

**Noise sensitivity sweep** (4 mechanisms × 3 SNR levels × 3 algorithms):

| Algorithm | Avg Adj F1 | Avg Ori F1 |
|-----------|-----------|-----------|
| PC        | 0.23      | 0.20      |
| GES       | 0.27      | 0.21      |
| SoftPriorGES | **0.85** | **0.33** |

SoftPriorGES maintains high adjacency F1 (~0.8–0.96) across all mechanisms and noise levels, while PC and GES degrade sharply — especially at SNR=1 where they often collapse to near-zero scores. Orientation F1 is more uniform across methods, which makes sense since the prior only provides adjacency information.

**Prior quality sweep** (4 error rates at fixed SNR=2):

Interestingly, SoftPriorGES is robust to prior error rate — adjacency F1 stays at ~0.84 even when 50% of priors are wrong. PC and GES are unaffected by priors (they don't use them), hovering at 0.35–0.38.

NOTEARS-based methods produced numerical overflow during optimisation (the `expm(W*W)` gradient grows unstable for larger weights). These need a fix before they can contribute meaningful results.

---

## What's next

1. Fix NOTEARS numerical stability (gradient clipping or smaller initial weights)
2. Run larger-scale sweeps: more nodes (10–20), more comprehensive SNR grids, and the real-world gene regulatory dataset
3. Analyse results more systematically — the current data is in CSVs but hasn't been properly interpreted yet
4. Start writing up findings for the dissertation

## Repository

All code is on GitHub: `trijitadhikary/QMUL-MSc-PROJECT-2025-26`
