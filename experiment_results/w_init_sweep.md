# Prior-Informed Weight Initialisation Sweep

**Date:** 2026-06-18
**Goal:** Test whether initialising NOTEARS weights with non-zero values for
present-prior edges (w_init_scale > 0) improves orientation accuracy over the
standard zero-centred random init.

## Setup

| Parameter | Value |
|-----------|-------|
| n_nodes | 10 |
| n_samples | 300 |
| edge_prob | 0.4 |
| SNR | 2.0 |
| Prior coverage | 80% |
| Prior error rate | 10% |
| Seeds | 0–9 |
| w_init_scale values | 0.0, 0.05, 0.1, 0.25, 0.5, 1.0 |
| Algorithms | SoftPriorNOTEARS, TwoStageHybrid |

## Results

### SoftPriorNOTEARS

| Mechanism | w_init | adjF1 (mean±std) | oriF1 (mean±std) |
|-----------|--------|-------------------|-------------------|
| linear | 0.00 | 0.534±0.074 | 0.308±0.052 |
| linear | 0.05 | 0.534±0.077 | 0.315±0.047 |
| linear | 0.10 | 0.534±0.077 | 0.314±0.051 |
| linear | 0.25 | 0.536±0.076 | 0.316±0.052 |
| linear | 0.50 | 0.536±0.074 | 0.320±0.049 |
| linear | 1.00 | 0.532±0.076 | 0.312±0.052 |
| tanh | 0.00 | **0.792±0.101** | **0.745±0.115** |
| tanh | 0.05 | 0.711±0.089 | 0.629±0.106 |
| tanh | 0.10 | 0.672±0.069 | 0.531±0.075 |
| tanh | 0.25 | 0.674±0.047 | 0.528±0.070 |
| tanh | 0.50 | 0.660±0.088 | 0.614±0.085 |
| tanh | 1.00 | 0.663±0.050 | 0.582±0.074 |

### TwoStageHybrid

| Mechanism | w_init | adjF1 (mean±std) | oriF1 (mean±std) |
|-----------|--------|-------------------|-------------------|
| linear | 0.00 | 0.667±0.077 | 0.427±0.046 |
| linear | 0.05 | 0.667±0.077 | 0.432±0.054 |
| linear | 0.10 | 0.667±0.077 | 0.431±0.049 |
| linear | 0.25 | 0.667±0.077 | 0.431±0.052 |
| linear | 0.50 | 0.667±0.077 | 0.430±0.051 |
| linear | 1.00 | 0.667±0.077 | 0.432±0.053 |
| tanh | 0.00 | **0.831±0.075** | **0.559±0.042** |
| tanh | 0.05 | 0.831±0.075 | 0.563±0.053 |
| tanh | 0.10 | 0.831±0.075 | 0.546±0.058 |
| tanh | 0.25 | 0.831±0.075 | 0.550±0.038 |
| tanh | 0.50 | 0.831±0.075 | 0.557±0.047 |
| tanh | 1.00 | 0.831±0.075 | 0.558±0.051 |

## Conclusion

Prior-informed weight initialisation provides no benefit in this setting:

- **SoftPriorNOTEARS on linear:** flat across all init values — the prior
  penalty term already supplies sufficient gradient signal.
- **SoftPriorNOTEARS on tanh:** init=0 (default) is best; any non-zero init
  degrades performance, likely because 10% prior error biases the initial
  weights toward incorrect edges.
- **TwoStageHybrid:** completely unaffected — the skeleton mask from Stage 1
  constrains the search so thoroughly that weight init is irrelevant.

**Decision:** feature reverted, not worth adding to thesis.
