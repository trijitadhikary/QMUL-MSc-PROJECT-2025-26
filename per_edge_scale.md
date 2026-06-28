# Per-Edge α_ij Scale — Algorithm Addition Summary

## What it does

Replaces the single global `prior_scale` with per-edge weights **α_ij** that multiply each statement's confidence λ_ij, giving finer-grained control over how much each prior statement influences the search.

## Before (global α)

```
penalty = prior_scale · Σ (λ_ij · violation_ij)
```

All edges share the same scale regardless of statement quality.

## After (per-edge α_ij)

```
penalty = Σ (α_ij · λ_ij · violation_ij)
```

Each edge has its own effective weight `w_ij = α_ij · λ_ij`, computed once at prior generation time and stored as `s.penalty_weight`.

## Changes

### `PriorStatement` (`src/generators/prior_knowledge.py:29`)
- New field `penalty_weight: float = 1.0` — stores the combined product α_ij × λ_ij.

### `_compute_penalty_weights()` (`src/generators/prior_knowledge.py:44`)
- New function that assigns α_ij per statement based on the chosen scheme.

### `PerEdgeScaleScheme` (`src/generators/prior_knowledge.py`)
- Three schemes defined: `"random"`, `"uniform"`, `"correctness_proportional"`.

### `generate_prior_knowledge()` (`src/generators/prior_knowledge.py`)
- New `per_edge_scale_scheme` parameter; calls `_compute_penalty_weights()` after generating statements.

### `_effective_weight(s, prior_scale, use_confidence_as_scale)` helper
- Added to both `soft_prior_ges.py` and `soft_prior_notears.py`.
- Dispatches: if `use_confidence_as_scale=True`, returns `s.penalty_weight`; otherwise returns `prior_scale * s.confidence` (backward compatible).
- All penalty/gradient functions use this as the sole call site change.

### `runner.py`
- `ExperimentConfig` and `RunResult` gain `prior_per_edge_scale_scheme` and `use_confidence_as_scale`.
- Wired through `_run_single_internal`.

## Results (300-run sweep)

| Scheme | Adj F1 | Ori F1 | SHD | vs baseline ΔadjF1 |
|--------|--------|--------|-----|--------------------|
| Baseline (global α) | 0.850 | 0.645 | 2.08 | — |
| Correctness-proportional | **0.863** | **0.661** | **1.87** | **+0.013** |
| Uniform | 0.849 | 0.642 | 2.09 | -0.001 |
| Random | 0.843 | 0.632 | 2.19 | -0.007 |

Correctness-proportional (α=2.0 for correct, 0.5 for incorrect) consistently beats baseline across all mechanisms and error rates. The gain is modest but free — no additional computation.

## Files modified/added

- `src/generators/prior_knowledge.py` — core data structure and weight computation
- `src/models/soft_prior_ges.py` — `_effective_weight` helper, `use_confidence_as_scale` parameter
- `src/models/soft_prior_notears.py` — same helper, plus `prior_scale *` removed at call site
- `src/models/two_stage_hybrid.py` — `use_confidence_as_scale` passed to both stages
- `src/experiments/runner.py` — config/result fields and wiring
- `run_per_edge_sweep.py` — sweep script (180 + 120 configs)
- `data/per_edge_scale_sweep.csv` — results
- `Reply.md`, `supervisor_reply.md`, `thesis.md`, `experiment_results.md` — documented
