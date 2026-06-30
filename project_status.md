# Project Status

## Goal
- Complete rich prior type experiment (ancestor, temporal_order), test impact of latent confounders, correct prior-guided search order with higher-powered replication, and finalise thesis with all corrections integrated.

## Constraints & Preferences
- Richer priors: ancestor (path exists i→j), temporal_order (i precedes j, no reverse path), edge (adjacency lookup). NOTEARS skips non-edge priors.
- Latent confounder experiment: pure-root hidden nodes → linear-Gaussian SEM; ground truth = observed-subgraph only.
- Bootstrap uncertainty: per-edge confidence = frequency in PC runs on 50 resamples, used as penalty_weight with `use_confidence_as_scale=True`.
- Prior search order replication: 10 seeds, 10/20 nodes, linear/tanh, to verify earlier +0.086 claim.
- thesis.docx must stay synced with thesis.md for final submission.

## Progress

### Done
- **Rich prior sweep** — 216 runs, fifth null result: edge priors best (adjF1=0.880), ancestor close (  −1.1%), temporal_order destroys orientation (oriF1=0.19 vs 0.66). Documented in `experiment_results.md` §9.
- **Fixed infinite-loop bug** in `_greedy_dag_search`: added `_SCORE_TOLERANCE=1e-10` at ADD/REMOVE/REVERSE comparison sites.
- **Created `src/generators/latent_confounders.py`** — `generate_latent_confounder_data()`: pure-root latent DAG, linear-Gaussian SEM, returns observed-subgraph only. Latent nodes require ≥2 connections to observed.
- **Runner integration** — added `n_latent`, `latent_edge_prob` to `ExperimentConfig` docstring/fields, `RunResult`, base dict, and latent generation path in `_run_single_internal`.
- **Latent confounder sweep** — 120 runs: SoftPriorGES shows monotonic −30% adjF1 as n_latent increases (0.963→0.782→0.638→0.589). First violated-assumption finding. Even at n_latent=4, SoftPriorGES beats every other algorithm's unconfounded baseline.
- **Prior search order scale sweep** — 120 runs, 10 seeds: earlier +0.086 adjF1 at 20 nodes was undersampling noise. Effect is zero across all conditions (−0.008 to +0.002). Corrected in all thesis files.
- **Uncertainty-aware bootstrap confidence** — Created `src/models/bootstrap_confidence.py`, integrated with `use_bootstrap_confidence` / `bootstrap_n_resamples` config fields. 90-run sweep: adjF1 neutral (+0.01), oriF1 collapses −94% (0.656→0.041). Seventh null result.
- **Thesis corrections across all formats** — Run count fixed (abstract: 2,800→4,400; methodology: 4,417+ across 22 sweeps). Search order §4.7.7 rewritten to null result. Stale +0.086 claims removed from Discussion §5.1. Latent confounder limitation updated. Appendix A.2 table overflow fixed (`l`→`p{3.8cm}`).
- **§4.8 Supplementary Experiments and Null Results** — Added to thesis.md, thesis.tex, thesis_full.tex with 5 subsections (Bayesian updating, active learning, penalty forms, richer prior types, uncertainty-aware bootstrap) plus summary. Totals 1,004 supplementary runs documented.
- **thesis.docx updated** — Abstract fixed to 4,400/22. §4.8 fully inserted. Validated (720 paragraphs, all checks pass).
- **Documentation reconciliation** — `experiment_results.md` header fixed to 2,500 (unique runs in file). `supervisor_reply.md` line 72 corrected (stale +0.086 claim→zero effect). `Reply.md` lines 118-122 corrected (same stale claim).
- **Syntax verification** — thesis.tex and thesis_full.tex both pass brace/begin-end balance checks.

### In Progress
- (none)

### Blocked
- (none)

## Key Decisions
- Latent confounders are pure root nodes — no edges among latents or observed→latent. Creates genuine confounding, not mediation.
- Ground truth = observed-subgraph adjacency. Metrics reflect theoretically recoverable structure.
- Bootstrap confidence uses PC on each resample (fast, no extra hyperparameters).
- Search order replication uses 10 seeds to achieve adequate statistical power (earlier 3-seed result was noise).
- Linear-Gaussian only for confounded data — simplest, most interpretable.
- Figure filenames left as-is (scrambled order in source doesn't affect compiled PDF since LaTeX has no auto-numbering).
- thesis.docx updated to stay synced with thesis.md for final submission.

## Next Steps
- Await supervisor feedback on corrected thesis and documentation.

## Critical Context
- Seven null results total: NOTEARS Bayesian updating, GES Bayesian updating, active learning, confidence penalty forms, richer prior types, uncertainty-aware bootstrap, prior search order (corrected +0.086→Δ=0).
- One positive finding: latent confounders degrade SoftPriorGES −30% monotonically (first violated-assumption result).
- Core thesis claims (SoftPriorGES > baselines, NOTEARS threshold fix, penalty calibration) unaffected by corrections.
- Total unique runs documented in `experiment_results.md`: 2,500 (2,170 original + 330 from sections 10–12). Project-wide total (all scripts): 4,417+ across 22 sweeps.
- 232 tests pass.
- Codebase uses `adj[i,j] = 1` meaning edge j→i (column-oriented, lower-triangular).
- thesis.pdf cannot be compiled in this environment (no LaTeX installed), but both .tex files pass syntax validation.

## Relevant Files
- `src/generators/latent_confounders.py`: new — `generate_latent_confounder_data()`.
- `src/models/bootstrap_confidence.py`: new — `estimate_bootstrap_confidences()`.
- `src/experiments/runner.py`: `ExperimentConfig` / `RunResult` — `n_latent`, `latent_edge_prob`, `use_bootstrap_confidence`, `bootstrap_n_resamples`.
- `run_latent_confounder_sweep.py`: 120-run sweep (completed).
- `run_uncertainty_aware_sweep.py`: 90-run sweep (completed).
- `run_prior_search_order_scale_sweep.py`: 120-run correction sweep (completed).
- `data/latent_confounder_sweep.csv`, `data/uncertainty_aware_sweep.csv`, `data/prior_search_order_scale_sweep.csv`.
- `tests/test_latent_confounders.py`: 7 tests.
- `tests/test_rich_priors.py`: 29 tests for rich prior types.
- `experiment_results.md`: §9 rich priors, §10 latent, §11 uncertainty-aware, §12 search order correction.
- `thesis.md`, `thesis_latex/thesis.tex`, `thesis_latex/thesis_full.tex`: all corrected with §4.8 added.
- `thesis.docx`: updated (abstract + §4.8).
- `Reply.md`, `supervisor_reply.md`: stale +0.086 claims fixed to zero-effect result.
- `reports/2026-06-28-latent-confounders.md`, `reports/2026-06-28-email-to-supervisor.txt`.

## Assessment (old vs. current thesis)

| Aspect | Old (16 June) | Current | Assessment |
|--------|-------------|---------|------------|
| Search order claim | Claimed +0.086 gain | Corrected to zero effect | **Positive** — removes a false positive. Better to correct pre-submission than have it caught at viva. |
| Latent confounders | Vague limitation: "No latent confounders" | Actual experiment: −30% monotonic degradation, but SPGES still beats all baselines | **Positive** — replaces hand-waving with data. First violated-assumption finding. |
| Null results | Not documented | §4.8 with 7 null results | **Positive** — shows thoroughness without harming core narrative. Every null points to the same conclusion (penalty mechanism works, extensions don't). |
| Run count | 14 sweeps, 2,789 runs | 22 sweeps, 4,417+ runs | **Positive** — more evidence. |
| Documentation | Inconsistent numbers | All files reconciled | **Positive** — cleaner for submission. |

The core thesis claims (SoftPriorGES > baselines, NOTEARS threshold fix, penalty calibration) are unchanged by any correction. The additions make the thesis more defensible — you can now say "we tested confounders, we tested 7 alternative ideas, the penalty mechanism is what matters" rather than leaving those as open questions.
