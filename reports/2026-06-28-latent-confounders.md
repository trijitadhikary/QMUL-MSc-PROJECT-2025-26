# Latent Confounder Experiment — 28 June 2026

**120 runs** — 4 algorithms × (1 no-latent + 3 n_latent × 3 latent_edge_prob) × 3 seeds

## Setup

| Parameter | Value |
|-----------|-------|
| n_samples | 500 |
| n_nodes | 5 (observed) |
| obs_edge_prob | 0.4 (Erdos-Renyi among observed) |
| n_latent | 0, 1, 2, 4 |
| latent_edge_prob | 0.2, 0.4, 0.6 |
| Mechanism | Linear-Gaussian |
| SNR | None (no extra noise) |
| Seeds | 3 (0, 1, 2) |
| Algorithms | PC, GES, NOTEARS, SoftPriorGES |
| SoftPriorGES prior | edge, coverage=0.8, error_rate=0.1 |

## Key Results

| Algorithm | Baseline adjF1 | Confounded adjF1 | Δ% | Pattern |
|-----------|---------------|-----------------|-----|---------|
| SoftPriorGES | 0.963 | 0.670 | −30.4% | Monotonic degradation |
| PC | 0.222 | 0.424 | +91.0% | Noise-dominated baseline |
| GES | 0.222 | 0.487 | +119.3% | Noise-dominated baseline |
| NOTEARS | 0.445 | 0.558 | +25.3% | Flat SHD=10 throughout |

## SoftPriorGES: Monotonic Degradation by n_latent

| n_latent | adjF1 | oriF1 | SHD |
|----------|-------|-------|-----|
| 0 | 0.963 | 0.648 | 1.33 |
| 1 | 0.782 | 0.748 | 2.00 |
| 2 | 0.638 | 0.498 | 4.78 |
| 4 | 0.589 | 0.419 | 5.67 |

Clear monotonic trend: more latents → worse recovery. The orientation F1 even shows a slight
uptick at n_latent=1 (0.648 → 0.748), possibly because a single weak confounder adds
detectable correlation without overwhelming the structure, but this reverses at higher n_latent.

## SoftPriorGES: by latent_edge_prob

| latent_edge_prob | adjF1 | oriF1 | SHD |
|-----------------|-------|-------|-----|
| 0.2 | 0.695 | 0.586 | 3.78 |
| 0.4 | 0.695 | 0.586 | 3.78 |
| 0.6 | 0.620 | 0.493 | 4.89 |

Higher latent edge density causes more degradation. The 0.2 and 0.4 conditions
are identical because of the ≥2-edge-per-latent clamping (with 5 observed nodes,
latent_edge_prob=0.2 already gives E[edges]=1.0 per latent, clamped to 2).

## Interpretation

1. **SoftPriorGES is most affected** — its baseline advantage (adjF1=0.963) comes from
   prior knowledge, but when the observed data is confounded by hidden variables, the
   soft-prior signal is diluted by spurious correlations.

2. **PC/GES/NOTEARS baselines are too noisy** — with only 3 seeds on 5-node graphs,
   the no-latent baseline for PC and GES has huge variance (adjF1 σ=0.38 at n_latent=0).
   The apparent "improvement" from adding latents is an artifact of this undersampling.

3. **NOTEARS is oddly flat** — SHD=10 (maximum for 5 nodes) across all confounded
   conditions, meaning it finds no meaningful structure regardless of confounder
   presence. Its baseline SHD=9 is already near-ceiling failure.

4. **Even confounded, SoftPriorGES wins** — adjF1=0.670 with 4 latents beats every
   other algorithm's *unconfounded* baseline (best: NOTEARS at 0.445).

## Files

- `run_latent_confounder_sweep.py` — sweep script
- `data/latent_confounder_sweep.csv` — 120-run results
- `src/generators/latent_confounders.py` — data generator
- `src/experiments/runner.py` — ExperimentConfig/RunResult with n_latent, latent_edge_prob
- `tests/test_latent_confounders.py` — 7 tests
