"""Experiment runner for causal discovery parameter sweeps.

Supports sweeping over:
  - noise levels (SNR)
  - prior error rates (reliability of domain knowledge)
  - prior coverage fractions
  - graph density (edge_prob)
  - graph topology (Erdős–Rényi, scale-free, degree-bounded)
  - algorithms: PC, GES, NOTEARS, SoftPriorGES, SoftPriorNOTEARS
  - data generators: linear, nonlinear (tanh / quadratic / cubic)

Each experimental condition is described by an ``ExperimentConfig``.
A full sweep runs many configs and collects ``RunResult`` objects that
can be converted to a pandas DataFrame for analysis.
"""

from __future__ import annotations

import traceback
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

if __package__ in {None, ""}:
	project_root = Path(__file__).resolve().parents[2]
	if str(project_root) not in sys.path:
		sys.path.insert(0, str(project_root))

import numpy as np
import pandas as pd

from src.generators.latent_confounders import generate_latent_confounder_data
from src.generators.linear_gaussian import generate_linear_gaussian_dag_data, inject_noise
from src.models.bootstrap_confidence import estimate_bootstrap_confidences
from src.generators.nonlinear_gaussian import generate_nonlinear_dag_data
from src.generators.prior_knowledge import PriorKnowledgeSet, PriorStatement, generate_prior_knowledge
from src.generators.real_data import load_sachs_dataset
from src.models.ges import run_ges
from src.models.notears import run_notears
from src.models.pc import run_pc
from src.models.result import AlgorithmResult
from src.models.soft_prior_ges import run_soft_prior_ges
from src.models.soft_prior_notears import run_soft_prior_notears
from src.models.two_stage_hybrid import run_two_stage_hybrid
from src.utils.metrics import StructuralMetrics, compute_structural_metrics


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

Algorithm = Literal["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS", "TwoStageHybrid"]
DataMechanism = Literal["linear", "tanh", "quadratic", "cubic", "sachs"]
GraphType = Literal["erdos_renyi", "scale_free", "degree_bounded"]


@dataclass(frozen=True)
class ExperimentConfig:
	"""Full specification of one experimental condition.

	Parameters
	----------
	n_samples:
		Number of observations to generate.
	n_nodes:
		Number of variables in the DAG.
	edge_prob:
		Bernoulli edge probability for random DAG generation (approximate
		for ``graph_type="scale_free"``).
	graph_type:
		DAG topology: ``"erdos_renyi"`` (default), ``"scale_free"``
		(Barabási–Albert + topological ordering), or ``"degree_bounded"``
		(Erdős–Rényi with in‑/out‑degree caps).
	max_in_degree:
		Maximum in-degree per node (only for ``graph_type="degree_bounded"``).
	max_out_degree:
		Maximum out-degree per node (only for ``graph_type="degree_bounded"``).
	mechanism:
		Data-generating mechanism: ``"linear"`` or a nonlinear variant.
	n_latent:
		Number of latent (hidden) confounders.  0 (default) means standard
		causal-sufficient data.  When > 0, ``latent_edge_prob`` controls
		the confounding strength.
	latent_edge_prob:
		Probability of an edge from each latent node to each observed node
		(clamped to at least 2 edges per latent).  Only used when
		``n_latent > 0``.
	snr:
		Signal-to-noise ratio for noise injection.  ``None`` means no noise
		is added beyond the generator's internal noise.
	algorithm:
		Which algorithm to run.
	prior_mode:
		Prior generation mode: ``"adjacency"`` or ``"orientation"``.
	prior_coverage:
		Fraction of pairs with a prior statement (used by soft-prior
		algorithms; ignored for PC, GES, NOTEARS baselines).  Meaning
		depends on *prior_mode* — see ``generate_prior_knowledge``.
	prior_error_rate:
		Fraction of prior statements that are deliberately incorrect.
	prior_confidence_scheme:
		How confidence weights are assigned: ``"fixed"``, ``"uniform_random"``,
		or ``"tiered"``.
	prior_per_edge_scale_scheme:
		If not ``None``, use per-edge penalty weights instead of global
		``prior_scale``.  Options: ``"random"``, ``"uniform"``,
		``"correctness_proportional"``.
	use_confidence_as_scale:
		If ``True``, pass ``use_confidence_as_scale=True`` to soft-prior
		models, making them use per-edge ``s.penalty_weight`` instead of
		``prior_scale × s.confidence``.
	use_bootstrap_confidence:
		If ``True``, override each prior statement's ``penalty_weight`` with
		its bootstrap frequency (frequency across PC runs on resampled data).
		Automatically sets ``use_confidence_as_scale=True`` at runtime.
	bootstrap_n_resamples:
		Number of bootstrap resamples for confidence estimation.  Only used
		when ``use_bootstrap_confidence=True``.
	prior_scale:
		Global multiplier for the prior penalty (soft-prior methods only).
		Ignored when *prior_scale_adaptive* is ``True`` or when
		*use_confidence_as_scale* is ``True``.
	prior_scale_adaptive:
		If ``True``, compute ``prior_scale`` from ``snr`` automatically.
		Uses ``_adaptive_prior_scale()`` — higher noise → higher scale.
	prior_present_penalty_scale:
		Multiplier on present (edge-exists) statement confidences.
	prior_absent_penalty_scale:
		Multiplier on absent (edge-forbidden) statement confidences.
	notears_lambda1:
		L1 regularisation strength for NOTEARS-based methods.
		Ignored when *notears_lambda1_adaptive* is ``True``.
	notears_lambda1_adaptive:
		If ``True``, scale ``notears_lambda1`` by ``sqrt(n_nodes / 10)``
		so that larger graphs receive stronger sparsity regularisation.
	notears_present_sharpness:
		α in exp(−α·w²) for NOTEARS "present" prior penalty.
	notears_w_threshold:
		Post-processing threshold: weights below this are zeroed.
	notears_present_penalty_shape:
		Shape function for NOTEARS present-prior penalties (``"exp"``,
		``"1_minus_exp"``, ``"log1p"``, or ``"l1"``).
	notears_prior_penalty_mode:
		Prior penalty mode for NOTEARS: ``"additive"`` (default) or
		``"multiplicative"``.
	notears_auto_w_threshold:
		If ``True``, override ``notears_w_threshold`` with the mechanism-
		optimal value (0.0 for linear, 0.1 for nonlinear + SoftPriorNOTEARS).
	notears_orient_from_weights:
		If ``True``, resolve 2-cycles by keeping the direction with larger
		absolute weight (NOTEARS methods only).
	notears_top_k_edges:
		If set, keep the *k* edges with largest absolute weight (NOTEARS
		methods only).  Overrides ``notears_w_threshold``.
	confidence_penalty_form:
		How the effective penalty weight maps to prior penalty contribution
		for SoftPriorGES: ``"linear"`` (default), ``"squared"``, or
		``"neg_log"``.
	bayesian_update_eta:
		Learning rate for Bayesian confidence updating.  0.0 (default)
		disables updating.  Affects NOTEARS-based and GES-based algorithms.
	bayesian_update_threshold:
		Weight magnitude threshold for agreement signal in Bayesian updating.
	bayesian_update_freq:
		Update confidences every N outer epochs (NOTEARS only).
	bayesian_update_rounds:
		Number of greedy-search + confidence-update rounds (GES only).
	bayesian_confidence_min, bayesian_confidence_max:
		Bounds for Bayesian-updated confidence values.
	dag_seed:
		Seed for DAG and data generation.
	prior_seed:
		Seed for prior knowledge generation.
	"""
	n_samples: int = 500
	n_nodes: int = 5
	edge_prob: float = 0.3
	graph_type: GraphType = "erdos_renyi"
	max_in_degree: int | None = None
	max_out_degree: int | None = None
	mechanism: DataMechanism = "linear"
	n_latent: int = 0
	latent_edge_prob: float = 0.4
	snr: float | None = None
	algorithm: Algorithm = "PC"
	prior_mode: str = "adjacency"
	prior_coverage: float = 1.0
	prior_error_rate: float = 0.0
	prior_confidence_scheme: str = "fixed"
	prior_per_edge_scale_scheme: str | None = None
	use_confidence_as_scale: bool = False
	use_bootstrap_confidence: bool = False
	bootstrap_n_resamples: int = 50
	prior_scale: float = 1.0
	prior_scale_adaptive: bool = True
	prior_present_penalty_scale: float = 1.0
	prior_absent_penalty_scale: float = 1.0
	prior_search_order: bool = False
	confidence_penalty_form: str = "linear"
	notears_lambda1: float = 0.1
	notears_lambda1_adaptive: bool = False
	notears_present_sharpness: float = 2.0
	notears_w_threshold: float = 0.3
	notears_present_penalty_shape: str = "exp"
	notears_prior_penalty_mode: str = "additive"
	notears_auto_w_threshold: bool = True
	notears_orient_from_weights: bool = False
	notears_top_k_edges: int | None = None
	bayesian_update_eta: float = 0.0
	bayesian_update_threshold: float = 0.1
	bayesian_update_freq: int = 5
	bayesian_update_rounds: int = 2
	bayesian_confidence_min: float = 0.05
	bayesian_confidence_max: float = 1.0
	prior_type: str = "edge"
	dag_seed: int = 7
	prior_seed: int = 0


# ---------------------------------------------------------------------------
# Run result
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
	"""Metrics and metadata for one completed experiment run.

	All ``StructuralMetrics`` fields are flattened at the top level so the
	object can be serialised to a dict / DataFrame row directly.
	"""
	# Config echo
	n_samples: int
	n_nodes: int
	edge_prob: float
	mechanism: str
	n_latent: int
	latent_edge_prob: float
	snr: float | None
	algorithm: str
	prior_mode: str
	prior_coverage: float
	prior_error_rate: float
	prior_confidence_scheme: str
	prior_per_edge_scale_scheme: str | None
	use_confidence_as_scale: bool
	use_bootstrap_confidence: bool
	bootstrap_n_resamples: int
	prior_scale: float
	prior_scale_adaptive: bool
	prior_present_penalty_scale: float
	prior_absent_penalty_scale: float
	prior_search_order: bool
	confidence_penalty_form: str
	prior_type: str
	notears_lambda1: float
	notears_lambda1_adaptive: bool
	notears_present_sharpness: float
	notears_w_threshold: float
	notears_present_penalty_shape: str
	notears_prior_penalty_mode: str
	notears_auto_w_threshold: bool
	notears_orient_from_weights: bool
	graph_type: str
	notears_top_k_edges: int | None
	bayesian_update_eta: float
	bayesian_update_threshold: float
	bayesian_update_freq: int
	bayesian_update_rounds: int
	bayesian_confidence_min: float
	bayesian_confidence_max: float
	dag_seed: int
	prior_seed: int
	max_in_degree: int | None = None
	max_out_degree: int | None = None

	# Metrics
	shd: int = 0
	adjacency_precision: float = 0.0
	adjacency_recall: float = 0.0
	adjacency_f1: float = 0.0
	orientation_precision: float = 0.0
	orientation_recall: float = 0.0
	orientation_f1: float = 0.0
	n_true_edges: int = 0
	n_estimated_edges: int = 0

	# Status
	success: bool = True
	error_message: str = ""

	def to_dict(self) -> dict:
		return asdict(self)


# ---------------------------------------------------------------------------
# Single-run executor
# ---------------------------------------------------------------------------

def run_single(config: ExperimentConfig) -> RunResult:
	"""Execute one experimental condition and return metrics.

	Parameters
	----------
	config:
		Full specification of the condition to run.

	Returns
	-------
	RunResult
		Metrics and metadata.  On algorithm failure, ``success=False`` and
		``error_message`` contains the traceback; all metric fields are 0.
	"""
	return _run_single_internal(config)


def _run_single_internal(
	config: ExperimentConfig,
	data_csv_path: Path | None = None,
	adjacency_csv_path: Path | None = None,
) -> RunResult:
	"""Internal single-run executor with optional dataset export paths."""
	# Base fields copied from config for the result row.
	base: dict[str, Any] = dict(
		n_samples=config.n_samples,
		n_nodes=config.n_nodes,
		edge_prob=config.edge_prob,
		graph_type=config.graph_type,
		max_in_degree=config.max_in_degree,
		max_out_degree=config.max_out_degree,
		mechanism=config.mechanism,
		n_latent=config.n_latent,
		latent_edge_prob=config.latent_edge_prob,
		snr=config.snr,
		algorithm=config.algorithm,
		prior_mode=config.prior_mode,
		prior_coverage=config.prior_coverage,
		prior_error_rate=config.prior_error_rate,
		prior_confidence_scheme=config.prior_confidence_scheme,
		prior_per_edge_scale_scheme=config.prior_per_edge_scale_scheme,
		use_confidence_as_scale=config.use_confidence_as_scale,
		use_bootstrap_confidence=config.use_bootstrap_confidence,
		bootstrap_n_resamples=config.bootstrap_n_resamples,
		prior_scale=config.prior_scale,
		prior_scale_adaptive=config.prior_scale_adaptive,
		prior_present_penalty_scale=config.prior_present_penalty_scale,
		prior_absent_penalty_scale=config.prior_absent_penalty_scale,
		prior_search_order=config.prior_search_order,
		confidence_penalty_form=config.confidence_penalty_form,
		prior_type=config.prior_type,
		notears_lambda1=config.notears_lambda1,
		notears_lambda1_adaptive=config.notears_lambda1_adaptive,
		notears_present_sharpness=config.notears_present_sharpness,
		notears_w_threshold=config.notears_w_threshold,
		notears_present_penalty_shape=config.notears_present_penalty_shape,
		notears_prior_penalty_mode=config.notears_prior_penalty_mode,
		notears_auto_w_threshold=config.notears_auto_w_threshold,
		notears_orient_from_weights=config.notears_orient_from_weights,
		notears_top_k_edges=config.notears_top_k_edges,
		bayesian_update_eta=config.bayesian_update_eta,
		bayesian_update_threshold=config.bayesian_update_threshold,
		bayesian_update_freq=config.bayesian_update_freq,
		bayesian_update_rounds=config.bayesian_update_rounds,
		bayesian_confidence_min=config.bayesian_confidence_min,
		bayesian_confidence_max=config.bayesian_confidence_max,
		dag_seed=config.dag_seed,
		prior_seed=config.prior_seed,
	)

	try:
		# 1. Generate / load data
		if config.n_latent > 0:
			dataset = generate_latent_confounder_data(
				n_samples=config.n_samples,
				n_observed=config.n_nodes,
				n_latent=config.n_latent,
				obs_edge_prob=config.edge_prob,
				latent_edge_prob=config.latent_edge_prob,
				seed=config.dag_seed,
			)
		elif config.mechanism == "sachs":
			dataset = load_sachs_dataset(
				n_samples=config.n_samples,
			)
		elif config.mechanism == "linear":
			dataset = generate_linear_gaussian_dag_data(
				n_samples=config.n_samples,
				n_nodes=config.n_nodes,
				edge_prob=config.edge_prob,
				seed=config.dag_seed,
				graph_type=config.graph_type,
				max_in_degree=config.max_in_degree,
				max_out_degree=config.max_out_degree,
			)
		else:
			dataset = generate_nonlinear_dag_data(
				n_samples=config.n_samples,
				n_nodes=config.n_nodes,
				edge_prob=config.edge_prob,
				mechanism=config.mechanism,  # type: ignore[arg-type]
				seed=config.dag_seed,
			)

		# 2. Inject noise if requested
		if config.snr is not None:
			dataset = inject_noise(dataset, snr=config.snr, seed=config.dag_seed)

		# Optional debug/export hook: persist generated observations and DAG.
		if data_csv_path is not None:
			data_csv_path.parent.mkdir(parents=True, exist_ok=True)
			dataset.data.to_csv(data_csv_path, index=False)
		if adjacency_csv_path is not None:
			adjacency_csv_path.parent.mkdir(parents=True, exist_ok=True)
			adj_df = pd.DataFrame(
				dataset.adjacency,
				index=dataset.node_names,
				columns=dataset.node_names,
			)
			adj_df.to_csv(adjacency_csv_path)

		# 3. Generate priors (needed for soft-prior methods; generated anyway
		#    so the same prior seed is used consistently across algorithms)
		# For rich prior types (ancestor/temporal_order), override prior_mode.
		_prior_mode = config.prior_mode
		if config.prior_type in ("ancestor", "temporal_order"):
			_prior_mode = "adjacency"
		priors: PriorKnowledgeSet = generate_prior_knowledge(
			dataset.adjacency,
			coverage=config.prior_coverage,
			error_rate=config.prior_error_rate,
			confidence_scheme=config.prior_confidence_scheme,  # type: ignore[arg-type]
			prior_mode=_prior_mode,  # type: ignore[arg-type]
			prior_type=config.prior_type,  # type: ignore[arg-type]
			per_edge_scale_scheme=config.prior_per_edge_scale_scheme,  # type: ignore[arg-type]
			seed=config.prior_seed,
		)

		# 3b. Bootstrap confidence override: replace penalty_weights with
		#     bootstrap-estimated edge frequencies.
		#     This forces use_confidence_as_scale=True at runtime so that the
		#     per-edge weights are used directly as the effective penalty scale.
		_use_confidence_as_scale = config.use_confidence_as_scale
		if config.use_bootstrap_confidence:
			boot_conf = estimate_bootstrap_confidences(
				dataset.data,
				n_resamples=config.bootstrap_n_resamples,
				seed=config.dag_seed,
			)
			stmt_list: list[PriorStatement] = []
			for s in priors.statements:
				bw = float(boot_conf[s.i, s.j])
				stmt_list.append(PriorStatement(
					i=s.i, j=s.j, prior_type=s.prior_type,
					edge_present=s.edge_present,
					confidence=s.confidence,
					penalty_weight=bw,
				))
			priors = PriorKnowledgeSet(
				statements=stmt_list,
				n_nodes=priors.n_nodes,
				error_rate=priors.error_rate,
				coverage=priors.coverage,
				prior_mode=priors.prior_mode,
			)
			_use_confidence_as_scale = True

		# 4. Apply mechanism-specific w_threshold override if requested
		w_threshold = config.notears_w_threshold
		if config.notears_auto_w_threshold:
			w_threshold = _optimal_w_threshold(config.mechanism, config.algorithm)

		# 5. Apply adaptive prior_scale if requested
		prior_scale = config.prior_scale
		if config.prior_scale_adaptive:
			prior_scale = _adaptive_prior_scale(config.snr)
			base["prior_scale"] = prior_scale

		# 5b. Apply adaptive lambda1 scaling if requested
		lambda1 = config.notears_lambda1
		if config.notears_lambda1_adaptive:
			lambda1 = config.notears_lambda1 * (config.n_nodes / 10) ** 0.5
			base["notears_lambda1"] = lambda1

		# 6. Run algorithm
		result: AlgorithmResult
		if config.algorithm == "PC":
			result = run_pc(dataset)
		elif config.algorithm == "GES":
			result = run_ges(dataset)
		elif config.algorithm == "NOTEARS":
			result = run_notears(
				dataset,
				lambda1=lambda1,
				w_threshold=w_threshold,
				orient_from_weights=config.notears_orient_from_weights,
				top_k_edges=config.notears_top_k_edges,
			)
		elif config.algorithm == "SoftPriorGES":
			result = run_soft_prior_ges(
				dataset, priors,
				prior_scale=prior_scale,
				present_penalty_scale=config.prior_present_penalty_scale,
				absent_penalty_scale=config.prior_absent_penalty_scale,
				prior_search_order=config.prior_search_order,
				use_confidence_as_scale=_use_confidence_as_scale,
				confidence_penalty_form=config.confidence_penalty_form,  # type: ignore[arg-type]
				bayesian_update_eta=config.bayesian_update_eta,
				bayesian_update_rounds=config.bayesian_update_rounds,
				bayesian_confidence_min=config.bayesian_confidence_min,
				bayesian_confidence_max=config.bayesian_confidence_max,
			)
		elif config.algorithm == "SoftPriorNOTEARS":
			result = run_soft_prior_notears(
				dataset, priors,
				prior_scale=prior_scale,
				lambda1=lambda1,
				present_sharpness=config.notears_present_sharpness,
				absent_penalty_scale=config.prior_absent_penalty_scale,
				present_penalty_shape=config.notears_present_penalty_shape,  # type: ignore[arg-type]
				prior_penalty_mode=config.notears_prior_penalty_mode,  # type: ignore[arg-type]
				w_threshold=w_threshold,
				orient_from_weights=config.notears_orient_from_weights,
				top_k_edges=config.notears_top_k_edges,
				use_confidence_as_scale=config.use_confidence_as_scale,
				bayesian_update_eta=config.bayesian_update_eta,
				bayesian_update_threshold=config.bayesian_update_threshold,
				bayesian_update_freq=config.bayesian_update_freq,
				bayesian_confidence_min=config.bayesian_confidence_min,
				bayesian_confidence_max=config.bayesian_confidence_max,
			)
		elif config.algorithm == "TwoStageHybrid":
			result = run_two_stage_hybrid(
				dataset, priors,
				prior_scale=prior_scale,
				present_penalty_scale=config.prior_present_penalty_scale,
				absent_penalty_scale=config.prior_absent_penalty_scale,
				lambda1=lambda1,
				present_sharpness=config.notears_present_sharpness,
				present_penalty_shape=config.notears_present_penalty_shape,  # type: ignore[arg-type]
				prior_penalty_mode=config.notears_prior_penalty_mode,  # type: ignore[arg-type]
				w_threshold=w_threshold,
				orient_from_weights=config.notears_orient_from_weights,
				top_k_edges=config.notears_top_k_edges,
				use_confidence_as_scale=config.use_confidence_as_scale,
				bayesian_update_eta=config.bayesian_update_eta,
				bayesian_update_threshold=config.bayesian_update_threshold,
				bayesian_update_freq=config.bayesian_update_freq,
				bayesian_confidence_min=config.bayesian_confidence_min,
				bayesian_confidence_max=config.bayesian_confidence_max,
			)
		else:
			raise ValueError(f"Unknown algorithm: {config.algorithm!r}")

		# 6. Compute metrics
		metrics: StructuralMetrics = compute_structural_metrics(
			result.true_adjacency, result.estimated_adjacency
		)

		return RunResult(
			**base,
			shd=metrics.shd,
			adjacency_precision=metrics.adjacency_precision,
			adjacency_recall=metrics.adjacency_recall,
			adjacency_f1=metrics.adjacency_f1,
			orientation_precision=metrics.orientation_precision,
			orientation_recall=metrics.orientation_recall,
			orientation_f1=metrics.orientation_f1,
			n_true_edges=metrics.n_true_edges,
			n_estimated_edges=metrics.n_estimated_edges,
			success=True,
		)

	except Exception:  # noqa: BLE001
		return RunResult(
			**base,
			success=False,
			error_message=traceback.format_exc(),
		)


def _format_for_filename(value: object) -> str:
	"""Create a filesystem-friendly token from a config value."""
	text = str(value).strip().lower().replace(" ", "_")
	text = text.replace(".", "p").replace("/", "-").replace("\\", "-")
	if text == "none":
		return "none"
	return "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in text)


def _adaptive_prior_scale(snr: float | None) -> float:
	"""Compute ``prior_scale`` from SNR.

	Lower SNR means noisier data, so the prior should have more influence.
	The mapping is ``min(max(2.0 / max(snr, 0.1), 1.0), 5.0)``.
	When ``snr`` is ``None`` (no injected noise), returns 1.0 (default).
	"""
	if snr is None:
		return 1.0
	return max(1.0, min(5.0, 2.0 / max(snr, 0.1)))


def _optimal_w_threshold(mechanism: str, algorithm: str) -> float:
	"""Return the optimal ``w_threshold`` for a given mechanism and algorithm.

	Based on the threshold sweep (see ``experiment_results.md`` §4):
	- Linear: 0.0 for both NOTEARS and SoftPriorNOTEARS
	- Tanh + SoftPriorNOTEARS: 0.1; Tanh + NOTEARS: 0.0
	- Other nonlinear (quadratic, cubic): default to 0.0
	"""
	is_notears = algorithm in ("NOTEARS", "SoftPriorNOTEARS", "TwoStageHybrid")
	if not is_notears:
		return 0.3
	mech = mechanism.lower()
	if mech == "linear":
		return 0.0
	if mech == "tanh" and algorithm == "SoftPriorNOTEARS":
		return 0.1
	return 0.0


# ---------------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------------

def run_sweep(
	configs: list[ExperimentConfig],
	verbose: bool = True,
	save_generated_data: bool = False,
	output_dir: str | Path = "data/generated",
) -> pd.DataFrame:
	"""Run a list of experiment configs and return results as a DataFrame.

	Parameters
	----------
	configs:
		List of ``ExperimentConfig`` objects to run sequentially.
	verbose:
		If ``True``, print progress and flag any failed runs.
	save_generated_data:
		If ``True``, save each generated dataset and true adjacency matrix as CSV.
	output_dir:
		Destination folder for generated CSV files when
		``save_generated_data=True``.

	Returns
	-------
	pd.DataFrame
		One row per config.  All ``RunResult`` fields are columns.
	"""
	results: list[dict] = []
	n = len(configs)
	base_output_dir = Path(output_dir)
	for idx, cfg in enumerate(configs, start=1):
		if verbose:
			print(f"[{idx:>4}/{n}] {cfg.algorithm:20s} snr={cfg.snr!s:>6}  "
				  f"err={cfg.prior_error_rate:.2f}  seed={cfg.dag_seed}", end="  ")

		data_csv_path: Path | None = None
		adjacency_csv_path: Path | None = None
		if save_generated_data:
			stem = (
				f"run_{idx:04d}"
				f"_alg-{_format_for_filename(cfg.algorithm)}"
				f"_mech-{_format_for_filename(cfg.mechanism)}"
				f"_snr-{_format_for_filename(cfg.snr)}"
				f"_seed-{cfg.dag_seed}"
			)
			data_csv_path = base_output_dir / f"{stem}_data.csv"
			adjacency_csv_path = base_output_dir / f"{stem}_adjacency.csv"

		run = _run_single_internal(
			cfg,
			data_csv_path=data_csv_path,
			adjacency_csv_path=adjacency_csv_path,
		)
		if verbose:
			if run.success:
				print(f"SHD={run.shd:>3}  adjF1={run.adjacency_f1:.3f}  oriF1={run.orientation_f1:.3f}")
			else:
				print("FAILED")
		results.append(run.to_dict())

	return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Convenience: build standard sweep configs
# ---------------------------------------------------------------------------

def build_noise_sweep(
	snr_values: list[float | None],
	algorithms: list[Algorithm],
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	mechanism: DataMechanism = "linear",
	prior_mode: str = "adjacency",
	prior_coverage: float = 0.8,
	prior_error_rate: float = 0.1,
	prior_scale: float = 1.0,
	prior_scale_adaptive: bool = True,
	prior_present_penalty_scale: float = 1.0,
	prior_absent_penalty_scale: float = 1.0,
	notears_lambda1: float = 0.1,
	notears_present_sharpness: float = 2.0,
	notears_w_threshold: float = 0.3,
	notears_present_penalty_shape: str = "exp",
	notears_prior_penalty_mode: str = "additive",
	seeds: list[int] | None = None,
) -> list[ExperimentConfig]:
	"""Build configs sweeping over SNR values for all specified algorithms.

	Parameters
	----------
	snr_values:
		List of SNR levels to test.  ``None`` means no injected noise.
	algorithms:
		Algorithms to include in the sweep.
	prior_mode:
		Prior generation mode (``"adjacency"`` or ``"orientation"``).
		When ``prior_type`` is not ``"edge"``, this field is unused and
		the prior type itself determines how statements are generated.
	prior_type:
		Type of prior constraint: ``"edge"`` (default), ``"ancestor"``,
		or ``"temporal_order"``.
	prior_present_penalty_scale:
		Multiplier on present statement confidences.
	prior_absent_penalty_scale:
		Multiplier on absent statement confidences.
	notears_present_penalty_shape:
		Shape function for NOTEARS present-prior penalties.
	notears_prior_penalty_mode:
		Prior penalty mode for NOTEARS (``"additive"`` or ``"multiplicative"``).
	seeds:
		DAG seeds for repeated runs.  Defaults to ``[7]`` (single run).

	Returns
	-------
	list[ExperimentConfig]
		One config per (snr, algorithm, seed) combination.
	"""
	if seeds is None:
		seeds = [7]
	configs: list[ExperimentConfig] = []
	for seed in seeds:
		for snr in snr_values:
			for alg in algorithms:
				configs.append(ExperimentConfig(
					n_samples=n_samples,
					n_nodes=n_nodes,
					edge_prob=edge_prob,
					mechanism=mechanism,
					snr=snr,
					algorithm=alg,
					prior_mode=prior_mode,
					prior_coverage=prior_coverage,
					prior_error_rate=prior_error_rate,
					prior_scale=prior_scale,
					prior_scale_adaptive=prior_scale_adaptive,
					prior_present_penalty_scale=prior_present_penalty_scale,
					prior_absent_penalty_scale=prior_absent_penalty_scale,
					notears_lambda1=notears_lambda1,
					notears_present_sharpness=notears_present_sharpness,
					notears_w_threshold=notears_w_threshold,
					notears_present_penalty_shape=notears_present_penalty_shape,
					notears_prior_penalty_mode=notears_prior_penalty_mode,
					dag_seed=seed,
					prior_seed=seed,
				))
	return configs


def build_threshold_sweep(
	threshold_values: list[float],
	algorithms: list[Algorithm],
	snr: float | None = 2.0,
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	mechanism: DataMechanism = "linear",
	prior_mode: str = "adjacency",
	prior_coverage: float = 0.8,
	prior_error_rate: float = 0.1,
	prior_scale: float = 1.0,
	prior_scale_adaptive: bool = True,
	prior_present_penalty_scale: float = 1.0,
	prior_absent_penalty_scale: float = 1.0,
	notears_lambda1: float = 0.1,
	notears_present_sharpness: float = 2.0,
	notears_present_penalty_shape: str = "exp",
	notears_prior_penalty_mode: str = "additive",
	seeds: list[int] | None = None,
) -> list[ExperimentConfig]:
	"""Build configs sweeping over ``w_threshold`` for NOTEARS-based algorithms.

	Parameters
	----------
	threshold_values:
		List of ``w_threshold`` values to test.
	algorithms:
		Algorithms to include (typically ``"NOTEARS"`` and/or
		``"SoftPriorNOTEARS"``).
	prior_mode:
		Prior generation mode.
	prior_present_penalty_scale:
		Multiplier on present statement confidences.
	prior_absent_penalty_scale:
		Multiplier on absent statement confidences.
	notears_present_penalty_shape:
		Shape function for NOTEARS present-prior penalties.
	notears_prior_penalty_mode:
		Prior penalty mode for NOTEARS (``"additive"`` or ``"multiplicative"``).
	seeds:
		DAG seeds for repeated runs.  Defaults to ``[7]``.

	Returns
	-------
	list[ExperimentConfig]
	"""
	if seeds is None:
		seeds = [7]
	configs: list[ExperimentConfig] = []
	for seed in seeds:
		for thr in threshold_values:
			for alg in algorithms:
				configs.append(ExperimentConfig(
					n_samples=n_samples,
					n_nodes=n_nodes,
					edge_prob=edge_prob,
					mechanism=mechanism,
					snr=snr,
					algorithm=alg,
					prior_mode=prior_mode,
					prior_coverage=prior_coverage,
					prior_error_rate=prior_error_rate,
					prior_scale=prior_scale,
					prior_scale_adaptive=prior_scale_adaptive,
					prior_present_penalty_scale=prior_present_penalty_scale,
					prior_absent_penalty_scale=prior_absent_penalty_scale,
					notears_lambda1=notears_lambda1,
					notears_present_sharpness=notears_present_sharpness,
					notears_w_threshold=thr,
					notears_present_penalty_shape=notears_present_penalty_shape,
					notears_prior_penalty_mode=notears_prior_penalty_mode,
					dag_seed=seed,
					prior_seed=seed,
				))
	return configs


def build_prior_quality_sweep(
	error_rates: list[float],
	algorithms: list[Algorithm],
	snr: float | None = 2.0,
	n_samples: int = 500,
	n_nodes: int = 5,
	edge_prob: float = 0.3,
	mechanism: DataMechanism = "linear",
	prior_mode: str = "adjacency",
	prior_coverage: float = 0.8,
	prior_scale: float = 1.0,
	prior_scale_adaptive: bool = True,
	prior_present_penalty_scale: float = 1.0,
	prior_absent_penalty_scale: float = 1.0,
	notears_lambda1: float = 0.1,
	notears_present_sharpness: float = 2.0,
	notears_w_threshold: float = 0.3,
	notears_present_penalty_shape: str = "exp",
	notears_prior_penalty_mode: str = "additive",
	seeds: list[int] | None = None,
) -> list[ExperimentConfig]:
	"""Build configs sweeping over prior error rates for all specified algorithms.

	Parameters
	----------
	error_rates:
		List of prior error rates to test (0.0 = perfect, 0.5 = random).
	algorithms:
		Algorithms to include.
	prior_mode:
		Prior generation mode.
	prior_present_penalty_scale:
		Multiplier on present statement confidences.
	prior_absent_penalty_scale:
		Multiplier on absent statement confidences.
	notears_present_penalty_shape:
		Shape function for NOTEARS present-prior penalties.
	notears_prior_penalty_mode:
		Prior penalty mode for NOTEARS (``"additive"`` or ``"multiplicative"``).
	seeds:
		DAG seeds for repeated runs.  Defaults to ``[7]``.

	Returns
	-------
	list[ExperimentConfig]
	"""
	if seeds is None:
		seeds = [7]
	configs: list[ExperimentConfig] = []
	for seed in seeds:
		for err in error_rates:
			for alg in algorithms:
				configs.append(ExperimentConfig(
					n_samples=n_samples,
					n_nodes=n_nodes,
					edge_prob=edge_prob,
					mechanism=mechanism,
					snr=snr,
					algorithm=alg,
					prior_mode=prior_mode,
					prior_coverage=prior_coverage,
					prior_error_rate=err,
					prior_scale=prior_scale,
					prior_scale_adaptive=prior_scale_adaptive,
					prior_present_penalty_scale=prior_present_penalty_scale,
					prior_absent_penalty_scale=prior_absent_penalty_scale,
					notears_lambda1=notears_lambda1,
					notears_present_sharpness=notears_present_sharpness,
					notears_w_threshold=notears_w_threshold,
					notears_present_penalty_shape=notears_present_penalty_shape,
					notears_prior_penalty_mode=notears_prior_penalty_mode,
					dag_seed=seed,
					prior_seed=seed,
				))
	return configs


def build_density_sweep(
	edge_prob_values: list[float],
	algorithms: list[Algorithm],
	snr: float | None = 2.0,
	n_samples: int = 500,
	n_nodes: int = 10,
	mechanism: DataMechanism = "linear",
	prior_mode: str = "adjacency",
	prior_coverage: float = 0.8,
	prior_error_rate: float = 0.1,
	prior_scale: float = 1.0,
	prior_scale_adaptive: bool = True,
	prior_present_penalty_scale: float = 1.0,
	prior_absent_penalty_scale: float = 1.0,
	notears_lambda1: float = 0.1,
	notears_present_sharpness: float = 2.0,
	notears_w_threshold: float = 0.3,
	notears_present_penalty_shape: str = "exp",
	notears_prior_penalty_mode: str = "additive",
	graph_type: GraphType = "erdos_renyi",
	max_in_degree: int | None = None,
	max_out_degree: int | None = None,
	seeds: list[int] | None = None,
) -> list[ExperimentConfig]:
	"""Build configs sweeping over edge probability (graph density).

	Parameters
	----------
	edge_prob_values:
		List of edge probabilities to test.
	algorithms:
		Algorithms to include.
	graph_type:
		DAG topology (default ``"erdos_renyi"``).  Pass ``"scale_free"`` or
		``"degree_bounded"`` to compare different graph families at matched
		density.
	max_in_degree, max_out_degree:
		Degree caps for ``graph_type="degree_bounded"``.
	seeds:
		DAG seeds for repeated runs.  Defaults to ``[7]``.

	Returns
	-------
	list[ExperimentConfig]
	"""
	if seeds is None:
		seeds = [7]
	configs: list[ExperimentConfig] = []
	for seed in seeds:
		for ep in edge_prob_values:
			for alg in algorithms:
				configs.append(ExperimentConfig(
					n_samples=n_samples,
					n_nodes=n_nodes,
					edge_prob=ep,
					graph_type=graph_type,
					max_in_degree=max_in_degree,
					max_out_degree=max_out_degree,
					mechanism=mechanism,
					snr=snr,
					algorithm=alg,
					prior_mode=prior_mode,
					prior_coverage=prior_coverage,
					prior_error_rate=prior_error_rate,
					prior_scale=prior_scale,
					prior_scale_adaptive=prior_scale_adaptive,
					prior_present_penalty_scale=prior_present_penalty_scale,
					prior_absent_penalty_scale=prior_absent_penalty_scale,
					notears_lambda1=notears_lambda1,
					notears_present_sharpness=notears_present_sharpness,
					notears_w_threshold=notears_w_threshold,
					notears_present_penalty_shape=notears_present_penalty_shape,
					notears_prior_penalty_mode=notears_prior_penalty_mode,
					dag_seed=seed,
					prior_seed=seed * 1000 + round(prior_error_rate * 100),
				))
	return configs
