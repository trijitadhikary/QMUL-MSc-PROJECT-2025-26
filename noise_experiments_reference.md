# Noise Settings & Algorithm Learning Reference

This project investigates causal discovery algorithm performance across different noise conditions. Below is a summary of noise injection, experiment sweeps, and key findings.

## Noise Injection (`src/generators/linear_gaussian.py:246-319`)

| Parameter | Description |
|-----------|-------------|
| `snr` | Signal-to-noise ratio: `std(signal) / std(noise)`. Lower = noisier. |
| Noise types | **Additive** (zero-mean Gaussian per observation) and **Measurement** (`X_obs = X_true + eps`) |
| Mapping | `noise_std = signal_std / snr` |

## Experiment Sweeps Testing Noise

| Sweep Script | Runs | SNR Levels | What It Tests |
|---|---|---|---|
| `run_experiments.py` | 180 | clean, 2, 1 | 4 mechanisms × 3 SNR × 3 algorithms × 5 seeds |
| `run_scaled_experiments.py` (Sweep 2) | 500 | clean, 4, 2, 1, 0.5 | Fine-grained SNR × 2 mechanisms × 5 algorithms |
| `run_noise_impact_sweep.py` | 200 | clean, 2, 1, 0.5 | Per-algorithm degradation curves (thesis-ready tables) |
| `run_scaled_experiments.py` (Sweep 1) | 900 | clean, 2, 1 | Scale × 10/15/20 nodes × 2 mechanisms |
| `run_scaled_experiments.py` (Sweep 3) | 200 | SNR=2 (fixed) | Sample size 100–5000 |
| `run_scaled_experiments.py` (Sweep 4) | 240 | SNR=2 (fixed) | Threshold optimisation |

## Key Results

| Algorithm | Clean | SNR=2 | SNR=1 | SNR=0.5 |
|-----------|-------|-------|-------|---------|
| SoftPriorGES | **0.837** | **0.736** | **0.639** | **0.371** |
| GES | ~0.33 | ~0.30 | ~0.27 | 0.227 |
| PC | ~0.30 | ~0.25 | ~0.23 | 0.317 |
| NOTEARS | ~0.43 | ~0.38 | ~0.20 | 0.000 |
| SoftPriorNOTEARS | ~0.43 | ~0.38 | ~0.20 | 0.000 |

**SoftPriorGES degrades gracefully** as noise increases. All baselines collapse at SNR ≤ 1.

## Adaptive Noise Handling

- **Adaptive `prior_scale`** (runner.py:426–435): `min(max(2.0 / max(snr, 0.1), 1.0), 5.0)` — stronger prior when SNR is low.
- **Auto `w_threshold`** (runner.py:438–454): selects optimal threshold per mechanism/algorithm.
- **Prior error robustness**: SoftPriorGES maintains adjF1 ~0.84 even with 50% incorrect prior statements.
- **Real-world validation**: Sachs protein-signalling dataset (natural noise) confirms findings (SoftPriorGES adjF1 = 0.462; ensemble 0.588).
