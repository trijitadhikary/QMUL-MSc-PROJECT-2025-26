# Final Submission File List

## 1. Thesis Document (primary deliverable)

| File | Comment |
|------|---------|
| `thesis_latex/thesis.pdf` | Final report (IEEEtran two-column, 10 pages, embedded figures) — ready for submission |
| `thesis_latex/thesis.tex` | LaTeX source |
| `thesis_latex/IEEEtran.cls` | IEEE class file needed to rebuild |
| `thesis_latex/figures/` | Figure PNGs referenced by the LaTeX source |

## 2. Source Code — Core Library (`src/`)

| File | Comment |
|------|---------|
| `src/main.py` | Entry point / CLI for running experiments |
| `src/models/notears.py` | NOTEARS continuous optimisation implementation |
| `src/models/ges.py` | GES score-based search wrapper |
| `src/models/pc.py` | PC constraint-based algorithm wrapper |
| `src/models/soft_prior_ges.py` | **SoftPriorGES** — proposed algorithm |
| `src/models/soft_prior_notears.py` | **SoftPriorNOTEARS** — proposed algorithm |
| `src/models/two_stage_hybrid.py` | Two-stage hybrid (GES skeleton + NOTEARS orientation) |
| `src/models/bootstrap_confidence.py` | Bootstrap confidence estimation for per-edge weights |
| `src/models/pc_experiment.py` | PC with custom experiment config |
| `src/models/result.py` | Result data class / serialisation |
| `src/generators/linear_gaussian.py` | Linear Gaussian SEM generator |
| `src/generators/nonlinear_gaussian.py` | Nonlinear (tanh/quad/cubic) SEM generator |
| `src/generators/prior_knowledge.py` | Prior knowledge generation with error injection |
| `src/generators/real_data.py` | Real dataset loader (Sachs) |
| `src/generators/latent_confounders.py` | Latent confounder data generator (causal insufficiency) |
| `src/experiments/runner.py` | Experiment runner: sweep logic, configuration |
| `src/utils/metrics.py` | Evaluation metrics (SHD, precision, recall, F1) |
| `src/utils/ensemble.py` | Ensemble combination of algorithms |
| `src/__init__.py` | Package init |

## 3. Experiment Scripts (reproducibility)

| File | Comment |
|------|---------|
| `run_experiments.py` | Initial 5-node noise & prior quality sweeps |
| `run_scaled_experiments.py` | Graph size scaling experiments (10/15/20 nodes) |
| `run_penalty_shape_sweep.py` | Ablation: SoftPriorNOTEARS penalty shapes |
| `run_multiplicative_sweep.py` | Ablation: multiplicative prior mode |
| `run_directional_prior_sweep.py` | Ablation: directional priors (coverage sweep) |
| `run_directional_prior_sweep2.py` | Ablation: directional priors (detailed) |
| `run_two_stage_hybrid_sweep.py` | Two-stage hybrid evaluation |
| `run_degree_sweep.py` | Degree cap symmetry/asymmetry sweep |
| `run_density_sweep.py` | Topology (ER / scale-free / degree-bounded) comparison |
| `run_sachs_sweep.py` | Real-data validation (Sachs protein signalling) |
| `run_noise_impact_sweep.py` | Focused noise impact analysis (5 SNR × 5 algorithms) |
| `run_rich_prior_sweep.py` | Richer prior types (ancestor / temporal_order) |
| `run_latent_confounder_sweep.py` | Latent confounder experiment (causal insufficiency) |
| `run_uncertainty_aware_sweep.py` | Bootstrap confidence-weighted penalties |
| `run_prior_search_order_scale_sweep.py` | Search order correction (10-seed replication) |
| `run_bayesian_update_sweep.py` | Bayesian prior updating (NOTEARS) |
| `run_bayesian_update_ges_sweep.py` | Bayesian prior updating (GES) |
| `run_active_learning_sweep.py` | Active learning sweep |
| `run_confidence_form_sweep.py` | Confidence penalty functional forms |

## 4. Analysis & Figure Scripts

| File | Comment |
|------|---------|
| `analyze_csvs.py` | Deep per-mechanism/per-SNR analysis producing `csv_deep_analysis.md` |
| `generate_figures.py` | Generates all 10 publication-quality figures from CSV data |

## 5. Generated Data (CSV Results)

| File | Comment |
|------|---------|
| `data/noise_sweep_results.csv` | 5-node noise × mechanism sweep |
| `data/noise_fine_sweep_results.csv` | 10-node fine-grained SNR sweep (all 5 algorithms) |
| `data/prior_quality_sweep_results.csv` | Prior error rate sweep (0–50%) |
| `data/scale_sweep_results.csv` | Graph size scaling (10/15/20 nodes) |
| `data/sample_sweep_results.csv` | Sample size sweep (100–5,000) |
| `data/threshold_sweep_results.csv` | NOTEARS w_threshold optimisation |
| `data/penalty_shape_sweep_results.csv` | Ablation: penalty shapes |
| `data/multiplicative_sweep_results.csv` | Ablation: multiplicative prior mode |
| `data/adaptive_scale_sweep_results.csv` | Ablation: adaptive prior scale by SNR |
| `data/directional_prior_sweep_results.csv` | Ablation: directional priors |
| `data/directional_prior_sweep2_results.csv` | Ablation: directional priors (extended) |
| `data/threshold_orient_sweep_results.csv` | Ablation: orientation from weights |
| `data/lambda1_scale_sweep_results.csv` | Ablation: scaled L1 regularisation |
| `data/sachs_sweep_results.csv` | Real-data validation (Sachs dataset) |
| `data/degree_sweep_results.csv` | Degree cap symmetry/asymmetry sweep |
| `data/density_sweep_results.csv` | Topology / density comparison |
| `data/topology_sweep_results.csv` | ER vs scale-free vs degree-bounded topologies |
| `data/noise_impact_results.csv` | Focused noise impact analysis |
| `data/two_stage_hybrid_sweep.csv` | Two-stage hybrid evaluation |
| `data/rich_prior_sweep.csv` | Richer prior types (ancestor / temporal_order) |
| `data/latent_confounder_sweep.csv` | Latent confounder experiment |
| `data/uncertainty_aware_sweep.csv` | Bootstrap confidence-weighted penalties |
| `data/prior_search_order_sweep.csv` | Original search order sweep |
| `data/prior_search_order_scale_sweep.csv` | Search order correction (10-seed) |
| `data/bayesian_update_sweep.csv` | Bayesian prior updating (NOTEARS) |
| `data/bayesian_update_ges_sweep.csv` | Bayesian prior updating (GES) |
| `data/active_learning_sweep.csv` | Active learning experiment |
| `data/confidence_form_sweep.csv` | Confidence penalty functional forms |
| `data/per_edge_scale_sweep.csv` | Per-edge penalty scaling |
| `data/w_init_sweep.csv` | Prior-informed weight initialisation |

## 6. Real-World Dataset

| File | Comment |
|------|---------|
| `data/real_datasets/sachs.csv` | Sachs protein-signalling data (11 vars, 853 obs) |

## 7. Analysis Outputs (Supplementary)

| File | Comment |
|------|---------|
| `data/csv_deep_analysis.md` | Per-condition breakdowns for all sweeps |
| `experiment_results.md` | Full sweep summary (2,500 unique runs across 12 sections) |

## 8. Figures (10 publication-quality PNGs)

| File | Comment |
|------|---------|
| `figures/fig1_f1_vs_snr.png` | F1 vs SNR, 10-node linear & tanh |
| `figures/fig2_algorithm_comparison.png` | Algorithm comparison across graph sizes |
| `figures/fig3_threshold_sweep.png` | NOTEARS w_threshold sweep |
| `figures/fig4_sample_size.png` | Sample size effect |
| `figures/fig5_prior_quality.png` | Prior error rate invariance |
| `figures/fig6_noise_mechanism.png` | Noise × mechanism interaction |
| `figures/fig7_scale_comparison.png` | Graph size scaling for all algorithms |
| `figures/fig8_improvement_heatmap.png` | Δ adjF1 heatmap (SoftPriorGES − GES) |
| `figures/fig9_orientation_comparison.png` | Orientation F1 comparison |
| `figures/fig10_precision_recall.png` | Precision–Recall scatter |

## 9. Unit Tests

| File | Comment |
|------|---------|
| `tests/test_baselines.py` | Baseline algorithm correctness |
| `tests/test_linear_gaussian.py` | Linear data generation |
| `tests/test_nonlinear_gaussian.py` | Nonlinear data generation |
| `tests/test_noise_injection.py` | SNR-controlled noise injection |
| `tests/test_prior_knowledge.py` | Prior generation and error injection |
| `tests/test_metrics.py` | Evaluation metric correctness |
| `tests/test_soft_prior_methods.py` | SoftPriorGES/NOTEARS correctness |
| `tests/test_runner.py` | Experiment runner integrity |
| `tests/test_real_data.py` | Real data loading |
| `tests/test_pc_experiment.py` | PC experiment config |
| `tests/test_main.py` | End-to-end pipeline |
| `tests/test_degree_density.py` | Graph generation, degree caps, topology comparison |
| `tests/test_latent_confounders.py` | Latent confounder data generation and experiment integration |
| `tests/test_rich_priors.py` | Ancestor and temporal_order prior types |
| `tests/test_active_learning.py` | Active learning query strategies |

## 10. Project Config

| File | Comment |
|------|---------|
| `requirements.txt` | Python dependencies (NumPy, SciPy, pandas, causallearn) |
| `README.md` | Project overview & usage |
| `Project_Definition.md` | Initial project proposal (include only if submission rules require it) |

## Optional to Exclude

| File | Reason |
|------|--------|
| `Project_Definition_MSc_Rev3.docx` | Early planning doc, redundant with `.md` version |
| `data/generated/` | Individual run files — aggregated CSVs above already contain all results |
| `.gitignore` | Git configuration only |
| `submission_files.md` | This checklist — personal reference only |
| `thesis_latex/Draft_dissertation.pdf` | Superseded draft (Jul 3); `thesis.pdf` is the final version |
| `thesis_latex/latex_check/`, `thesis.aux` (root), `*.fls`, `*.fdb_latexmk` | LaTeX build artefacts |
| `.venv/`, `.pytest_cache/`, `__pycache__/`, `node_modules/`, `package*.json` | Environment / tooling only |
| `thesis.md`, `progress_report.md`, `Reply.md`, `two_stage_hybrid_thoughts.md` | Drafts / process notes — excluded by decision |
| `followup_progress_email.md`, `implementation_narrative.md`, `implementation_presentation.md`, `noise_experiments_reference.md`, `per_edge_scale.md`, `presentation_questions.md`, `project_architecture.md`, `data/directional_prior_results*.md`, `reports/`, `experiment_results/w_init_sweep.md` | Working notes, not deliverables |
