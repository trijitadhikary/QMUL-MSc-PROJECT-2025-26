# Directional Prior Sweep 2 — Higher prior_scale

Run: 2026-06-02 21:04
Settings: n_nodes=10, n_samples=300, mechanism=linear, snr=2.0, seeds=10

Total: 160 runs, 0 failed, 1.3 min

## Orientation F1

| Algorithm | Label | mean | std |
|-----------|-------|------|-----|
| SoftPriorGES | mode=adjacency, cov=0.8, scale=1.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=10.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=2.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=5.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=10.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=2.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=5.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=5.0, pres=3.0, abs=1.0 | 0.291 | 0.109 |
| SoftPriorNOTEARS | mode=adjacency, cov=0.8, scale=1.0 | 0.306 | 0.052 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=10.0 | 0.311 | 0.051 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=2.0 | 0.31 | 0.05 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=5.0 | 0.31 | 0.049 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=10.0 | 0.315 | 0.048 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=2.0 | 0.309 | 0.047 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=5.0 | 0.312 | 0.049 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=5.0, pres=3.0, abs=1.0 | 0.312 | 0.049 |

## Adjacency F1

| Algorithm | Label | mean | std |
|-----------|-------|------|-----|
| SoftPriorGES | mode=adjacency, cov=0.8, scale=1.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=10.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=2.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.5, scale=5.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=10.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=2.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=5.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, scale=5.0, pres=3.0, abs=1.0 | 0.643 | 0.065 |
| SoftPriorNOTEARS | mode=adjacency, cov=0.8, scale=1.0 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=10.0 | 0.535 | 0.076 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=2.0 | 0.534 | 0.072 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, scale=5.0 | 0.533 | 0.074 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=10.0 | 0.536 | 0.074 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=2.0 | 0.532 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=5.0 | 0.534 | 0.075 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, scale=5.0, pres=3.0, abs=1.0 | 0.534 | 0.075 |

## Best vs Baseline

- **SoftPriorGES**: baseline=0.291 -> best=0.291 (delta=+0.000, +0.0%)
- **SoftPriorNOTEARS**: baseline=0.306 -> best=0.315 (delta=+0.009, +2.9%)
