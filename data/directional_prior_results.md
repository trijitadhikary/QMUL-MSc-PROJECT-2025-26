# Directional Prior Sweep Results

Run: 2026-06-02 21:02
Settings: n_nodes=10, n_samples=300, mechanism=linear, snr=2.0, seeds=10

Total runs: 160, failed: 0, elapsed: 1.2 min

## Adjacency F1

| Algorithm | Label | mean | std |
|-----------|-------|------|-----|
| SoftPriorGES | mode=adjacency, cov=0.8 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.3 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.5 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.5, pres=2.0, abs=1.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, err=0.1 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=0.8, pres=2.0, abs=1.0 | 0.643 | 0.065 |
| SoftPriorGES | mode=orientation, cov=1.0 | 0.643 | 0.065 |
| SoftPriorNOTEARS | mode=adjacency, cov=0.8 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.3 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, pres=2.0, abs=1.0 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8 | 0.534 | 0.072 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, err=0.1 | 0.533 | 0.073 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, pres=2.0, abs=1.0 | 0.534 | 0.072 |
| SoftPriorNOTEARS | mode=orientation, cov=1.0 | 0.536 | 0.074 |

## Orientation F1 (key metric)

| Algorithm | Label | mean | std |
|-----------|-------|------|-----|
| SoftPriorGES | mode=adjacency, cov=0.8 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.3 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.5 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.5, pres=2.0, abs=1.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, err=0.1 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=0.8, pres=2.0, abs=1.0 | 0.291 | 0.109 |
| SoftPriorGES | mode=orientation, cov=1.0 | 0.291 | 0.109 |
| SoftPriorNOTEARS | mode=adjacency, cov=0.8 | 0.306 | 0.052 |
| SoftPriorNOTEARS | mode=orientation, cov=0.3 | 0.31 | 0.049 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5 | 0.311 | 0.048 |
| SoftPriorNOTEARS | mode=orientation, cov=0.5, pres=2.0, abs=1.0 | 0.311 | 0.048 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8 | 0.308 | 0.051 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, err=0.1 | 0.309 | 0.049 |
| SoftPriorNOTEARS | mode=orientation, cov=0.8, pres=2.0, abs=1.0 | 0.308 | 0.051 |
| SoftPriorNOTEARS | mode=orientation, cov=1.0 | 0.312 | 0.048 |

## Best orientation F1 per algorithm

- **SoftPriorGES**: best = 0.291 +/- 0.109  (`mode=adjacency, cov=0.8`)
- **SoftPriorNOTEARS**: best = 0.312 +/- 0.048  (`mode=orientation, cov=1.0`)

## vs. Baseline (adjacency mode)

- **SoftPriorGES**: baseline ori F1 = 0.291 -> best directional = 0.291 (delta = +0.000, +0.0%)
- **SoftPriorNOTEARS**: baseline ori F1 = 0.306 -> best directional = 0.312 (delta = +0.006, +2.0%)
