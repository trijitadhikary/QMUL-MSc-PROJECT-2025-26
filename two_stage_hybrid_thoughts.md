# Two-Stage Hybrid Prior Approach — Design Analysis

**Question asked:** "Two-stage hybrid: Use priors as a structural constraint during stage 1 (find the skeleton via PC or GES with prior-informed test ordering), then as soft preferences during stage 2 (orient edges with NOTEARS). The prior plays a fundamentally different role in each stage: is this incorporated in this project?"

## Answer: Yes — fully implemented in `src/models/two_stage_hybrid.py` (138 lines)

### Implementation

| Stage | Algorithm | Prior Role | Mechanism |
|-------|-----------|------------|-----------|
| **Stage 1** (skeleton) | GES greedy search (`_greedy_dag_search` from `soft_prior_ges.py`) | **Structural constraint** | `prior_search_order=True` — present-prior edges evaluated first in ADD phase; absent-prior edges deprioritised. Discrete penalty on BIC score steers search toward skeleton matching prior adjacency claims. |
| **Stage 2** (orientation) | NOTEARS (`run_soft_prior_notears` from `soft_prior_notears.py`) | **Soft directional preference** | Hard `skeleton_mask` from Stage 1 restricts which edges can exist. Same priors now bias direction via differentiable penalty. |

### Docstring (lines 3-18) explicitly states the dual-role design:

> "The same prior knowledge thus plays a fundamentally different role in each stage — structural constraint (via score + ordering) in Stage 1, soft directional preference in Stage 2."

### Sweep script: `run_two_stage_hybrid_sweep.py`

Compares TwoStageHybrid against standalone GES, SoftPriorGES, and SoftPriorNOTEARS.

### Runner dispatch: `src/experiments/runner.py:392-405`

The `TwoStageHybrid` algorithm is registered alongside PC, GES, NOTEARS, SoftPriorGES, SoftPriorNOTEARS in the experiment runner.

### Key difference from user's description

User mentions "PC or GES" for Stage 1. The implementation uses **GES** (SoftPriorGES's `_greedy_dag_search`), not PC. The prior-informed test ordering is achieved via the greedy ADD-phase reordering in SoftPriorGES, not via PC's conditional independence tests.
