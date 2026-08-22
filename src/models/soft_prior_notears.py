"""Soft-prior-augmented NOTEARS for causal discovery.

Extends the linear NOTEARS objective with a differentiable prior penalty term:

    S_total(W) = loss(W) + acyclicity_term(W) + Σ_{(i,j)∈P} λ_ij · penalty_ij(W)

where:

* For **present** priors (prior claims edge i→j exists):
      penalty_ij(W) = shape(W[i,j], α)
  The shape function can be one of several options controlled by the
  ``present_penalty_shape`` parameter:

  ===============  ==========================  ===================================
  Shape            Formula                     Gradient behaviour
  ===============  ==========================  ===================================
  ``"exp"``        exp(−α · w²)                Decays to 0; little signal at |w|>1
  ``"1_minus_exp"`` 1 − exp(−α · w²)          Saturates at 1; sustained gradient
  ``"log1p"``      log(1 + w²)                Logarithmic; gentle everywhere
  ``"l1"``         sqrt(w² + ε) ≈ |w|         Constant gradient for all |w|>0
  ===============  ==========================  ===================================

* For **absent** priors (prior claims edge i→j is absent):
      penalty_ij(W) = W[i,j]²
  This is 0 when W[i,j] = 0 and increases with edge strength, penalising the
  optimiser for placing weight on forbidden edges.

All penalties are smooth and provide analytic gradients, allowing seamless
integration into the augmented Lagrangian loop inherited from NOTEARS.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import PriorKnowledgeSet, PriorStatement, update_prior_confidences
from src.models.notears import _weights_to_adjacency
from src.models.result import AlgorithmResult

PresentPenaltyShape = Literal["exp", "1_minus_exp", "log1p", "l1"]
PriorPenaltyMode = Literal["additive", "multiplicative"]


# ---------------------------------------------------------------------------
# Prior penalty (continuous / differentiable)
# ---------------------------------------------------------------------------

def _effective_weight(s: PriorStatement, prior_scale: float, use_confidence_as_scale: bool) -> float:
	"""Return the effective penalty weight for a single statement.

	When ``use_confidence_as_scale=True``, uses per-edge ``s.penalty_weight``
	directly.  Otherwise returns ``prior_scale × λ_ij`` (current behaviour).
	"""
	return s.penalty_weight if use_confidence_as_scale else prior_scale * s.confidence


def _prior_penalty_and_grad(
	W: np.ndarray,
	priors: PriorKnowledgeSet,
	present_sharpness: float,
	absent_penalty_scale: float = 1.0,
	present_penalty_shape: PresentPenaltyShape = "exp",
	prior_scale: float = 1.0,
	use_confidence_as_scale: bool = False,
) -> tuple[float, np.ndarray]:
	"""Compute the total soft-prior penalty and its gradient w.r.t. W.

	Parameters
	----------
	W:
		Current weight matrix (d × d).
	priors:
		Prior knowledge set produced by ``generate_prior_knowledge``.
	present_sharpness:
		α (shape parameter) for present penalties.  Interpretation depends
		on ``present_penalty_shape`` (see module docstring).
	absent_penalty_scale:
		Multiplier on the weight of *absent* (edge-forbidden) statements,
		allowing asymmetric weighting between forward and reverse directional
		priors.  1.0 = treat present and absent statements equally (default).
	present_penalty_shape:
		Shape function for present-prior penalties (default ``"exp"``).
	prior_scale:
		Global multiplier for the prior penalty when
		``use_confidence_as_scale=False`` (default).  Ignored when ``True``.
	use_confidence_as_scale:
		If ``True``, use per-edge ``s.penalty_weight`` instead of
		``prior_scale × s.confidence``.

	Returns
	-------
	tuple[float, np.ndarray]
		(penalty_value, gradient matrix of same shape as W).  Both already
		include the effective scaling (``prior_scale × λ`` or ``α``).
	"""
	penalty = 0.0
	grad = np.zeros_like(W)
	eps = 1e-8

	for s in priors.statements:
		if s.prior_type != "edge":
			continue  # NOTEARS only supports edge-level priors
		i, j = s.i, s.j
		lam = _effective_weight(s, prior_scale, use_confidence_as_scale)
		w_ij = W[i, j]
		w2 = w_ij ** 2
		if s.edge_present:
			if present_penalty_shape == "exp":
				exp_term = np.exp(-present_sharpness * w2)
				penalty += lam * exp_term
				grad[i, j] += -2.0 * present_sharpness * lam * w_ij * exp_term
			elif present_penalty_shape == "1_minus_exp":
				exp_term = np.exp(-present_sharpness * w2)
				penalty += lam * (1.0 - exp_term)
				grad[i, j] += 2.0 * present_sharpness * lam * w_ij * exp_term
			elif present_penalty_shape == "log1p":
				penalty += lam * np.log(1.0 + w2)
				grad[i, j] += 2.0 * lam * w_ij / (1.0 + w2 + eps)
			elif present_penalty_shape == "l1":
				smoothed = np.sqrt(w2 + eps)
				penalty += lam * smoothed
				grad[i, j] += lam * w_ij / (smoothed + eps)
			else:
				raise ValueError(
					f"Unknown present_penalty_shape: {present_penalty_shape!r}"
				)
		else:
			penalty += lam * absent_penalty_scale * w2
			grad[i, j] += 2.0 * lam * absent_penalty_scale * w_ij

	return penalty, grad


# ---------------------------------------------------------------------------
# NOTEARS core (reused from notears.py, extended with prior term)
# ---------------------------------------------------------------------------

def _acyclicity(W: np.ndarray) -> float:
	d = W.shape[0]
	W_sq = W * W
	if np.any(W_sq > 50):
		return np.inf
	return float(np.trace(expm(W_sq)) - d)


def _acyclicity_grad(W: np.ndarray) -> np.ndarray:
	W_sq = W * W
	if np.any(W_sq > 50):
		return np.full_like(W, np.nan)
	return expm(W_sq).T * (2.0 * W)


def _loss_and_grad(W: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray]:
	n = X.shape[0]
	residual = X - X @ W.T
	loss = 0.5 * np.sum(residual ** 2) / n
	grad = -X.T @ residual / n
	return loss, grad


def _soft_prior_notears_linear(
	X: np.ndarray,
	priors: PriorKnowledgeSet,
	lambda1: float,
	prior_scale: float,
	present_sharpness: float,
	absent_penalty_scale: float = 1.0,
	present_penalty_shape: PresentPenaltyShape = "exp",
	prior_penalty_mode: PriorPenaltyMode = "additive",
	max_iter: int = 100,
	h_tol: float = 1e-8,
	rho_max: float = 1e16,
	w_threshold: float = 0.3,
	skeleton_mask: np.ndarray | None = None,
	use_confidence_as_scale: bool = False,
	bayesian_update_eta: float = 0.0,
	bayesian_update_threshold: float = 0.1,
	bayesian_update_freq: int = 5,
	bayesian_confidence_min: float = 0.05,
	bayesian_confidence_max: float = 1.0,
) -> np.ndarray:
	"""Augmented Lagrangian loop with soft prior penalty (internal).

	``prior_penalty_mode`` controls how prior information enters the objective:

	* ``"additive"`` (default): Σ W_ij · penalty_ij(W) is added to the
	  objective, where W_ij is the effective weight (prior_scale × λ_ij
	  or per-edge α).  The standard scalar L1 term lambda₁ · ||W||₁ is
	  always present.
	* ``"multiplicative"``: no additive penalty.  Instead the L1 coefficient
	  is modulated per edge: for present priors L1 is reduced (multiplied by
	  max(0, 1 - prior_scale)), for absent priors it is increased (multiplied
	  by 1 + prior_scale).  Edges with no prior use the base lambda₁.

	When ``skeleton_mask`` is provided (a (d × d) binary matrix), weights
	are zeroed outside the skeleton after each update, constraining NOTEARS
	to only orient edges present in the mask.  This is used by the two-stage
	hybrid (Stage 2).
	"""
	n, d = X.shape
	W = np.random.default_rng(0).normal(0, 0.01 / max(d, 1), (d, d))
	if skeleton_mask is not None:
		W *= skeleton_mask
	np.fill_diagonal(W, 0.0)
	rho = 1.0
	alpha = 0.0
	h_prev = np.inf

	# Pre-compute per-edge L1 multipliers for multiplicative mode.
	if prior_penalty_mode == "multiplicative":
		l1_mult = np.full((d, d), lambda1, dtype=float)
		np.fill_diagonal(l1_mult, 0.0)
		for s in priors.statements:
			if s.prior_type != "edge":
				continue
			if s.edge_present:
				l1_mult[s.i, s.j] *= max(0.0, 1.0 - prior_scale)
			else:
				l1_mult[s.i, s.j] *= 1.0 + prior_scale

	def _objective(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
		W_ = w_flat.reshape(d, d)
		loss, g_loss = _loss_and_grad(W_, X)
		h = _acyclicity(W_)
		g_h = _acyclicity_grad(W_)
		if not np.isfinite(h) or np.any(np.isnan(g_h)):
			return np.inf, np.zeros_like(w_flat)
		if prior_penalty_mode == "additive":
			prior_pen, g_prior = _prior_penalty_and_grad(
				W_, priors, present_sharpness, absent_penalty_scale, present_penalty_shape,
				prior_scale, use_confidence_as_scale,
			)
			aug_lag = loss + (alpha + 0.5 * rho * h) * h + prior_pen
			g_aug_lag = g_loss + (alpha + rho * h) * g_h + g_prior
		else:
			aug_lag = loss + (alpha + 0.5 * rho * h) * h
			g_aug_lag = g_loss + (alpha + rho * h) * g_h
		g_norm = np.linalg.norm(g_aug_lag)
		if g_norm > 1e3:
			g_aug_lag *= 1e3 / g_norm
		return aug_lag, g_aug_lag.ravel()

	for iteration in range(max_iter):
		w_pos_neg_init = np.concatenate([
			np.maximum(W, 0).ravel(),
			np.maximum(-W, 0).ravel(),
		])
		bounds = [(0.0, None)] * (2 * d * d)

		def _obj_split(w_pos_neg: np.ndarray) -> tuple[float, np.ndarray]:
			w_pos = w_pos_neg[:d * d].reshape(d, d)
			w_neg = w_pos_neg[d * d:].reshape(d, d)
			W_ = w_pos - w_neg
			np.fill_diagonal(W_, 0.0)
			val, g = _objective(W_.ravel())
			if prior_penalty_mode == "multiplicative":
				val += np.sum(l1_mult * (w_pos + w_neg))
				g_pos = g + l1_mult.ravel()
				g_neg = -g + l1_mult.ravel()
			else:
				val += lambda1 * (w_pos.sum() + w_neg.sum())
				g_pos = g + lambda1
				g_neg = -g + lambda1
			return val, np.concatenate([g_pos, g_neg])

		result = minimize(
			_obj_split,
			w_pos_neg_init,
			method="L-BFGS-B",
			jac=True,
			bounds=bounds,
			options={"maxiter": 1000, "ftol": 1e-8, "gtol": 1e-7},
		)
		w_pos_neg_opt = result.x
		w_pos = w_pos_neg_opt[:d * d].reshape(d, d)
		w_neg = w_pos_neg_opt[d * d:].reshape(d, d)
		W = w_pos - w_neg
		np.fill_diagonal(W, 0.0)
		if skeleton_mask is not None:
			W *= skeleton_mask  # enforce skeleton constraint

		# Bayesian confidence update (every bayesian_update_freq epochs)
		if bayesian_update_eta > 0.0 and (iteration + 1) % bayesian_update_freq == 0:
			priors = update_prior_confidences(
				priors, W, eta=bayesian_update_eta,
				agreement_threshold=bayesian_update_threshold,
				confidence_min=bayesian_confidence_min,
				confidence_max=bayesian_confidence_max,
			)

		h = _acyclicity(W)
		if h <= h_tol:
			break
		if h > 0.25 * h_prev:
			rho = min(rho * 10.0, rho_max)
		alpha += rho * h
		h_prev = h

	W[np.abs(W) < w_threshold] = 0.0
	if skeleton_mask is not None:
		W *= skeleton_mask  # final enforcement
	return W


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

def run_soft_prior_notears(
	dataset: SyntheticDataset,
	priors: PriorKnowledgeSet,
	lambda1: float = 0.1,
	prior_scale: float = 1.0,
	present_sharpness: float = 2.0,
	absent_penalty_scale: float = 1.0,
	present_penalty_shape: PresentPenaltyShape = "exp",
	prior_penalty_mode: PriorPenaltyMode = "additive",
	orient_from_weights: bool = False,
	top_k_edges: int | None = None,
	max_iter: int = 100,
	h_tol: float = 1e-8,
	rho_max: float = 1e16,
	w_threshold: float = 0.3,
	skeleton_mask: np.ndarray | None = None,
	use_confidence_as_scale: bool = False,
	bayesian_update_eta: float = 0.0,
	bayesian_update_threshold: float = 0.1,
	bayesian_update_freq: int = 5,
	bayesian_confidence_min: float = 0.05,
	bayesian_confidence_max: float = 1.0,
) -> AlgorithmResult:
	"""Run soft-prior-augmented NOTEARS on a pre-generated dataset.

	When ``prior_penalty_mode="additive"`` (default), the objective is:

	    min  (1/2n)||X − X W^T||² + λ₁||W||₁
	         + Σ_{(i,j)∈P} W_ij · penalty_ij(W)
	    s.t. h(W) = 0

	where ``W_ij = prior_scale × λ_ij`` when ``use_confidence_as_scale=False``,
	or ``W_ij = α_ij`` (per-edge from ``s.penalty_weight``) when ``True``.

	When ``prior_penalty_mode="multiplicative"``, the prior modulates the L1
	coefficient per edge instead of adding a separate penalty term.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	priors:
		``PriorKnowledgeSet`` from ``generate_prior_knowledge``.  Only nodes
		whose indices fall within ``[0, n_nodes)`` are used.
	lambda1:
		Base L1 sparsity regularisation on W.
	prior_scale:
		In additive mode: global multiplier for the prior penalty when
		``use_confidence_as_scale=False``.  Ignored when ``True``.
		In multiplicative mode: modulation strength — present edges get L1
		multiplied by ``max(0, 1 - prior_scale)``, absent edges by
		``1 + prior_scale``.  Set to 0 for standard NOTEARS.
	present_sharpness:
		α parameter in present penalties (additive mode only).
	absent_penalty_scale:
		Multiplier on absent-statement weights (additive mode only).
	present_penalty_shape:
		Shape function for present-prior penalties (additive mode only).
	prior_penalty_mode:
		``"additive"`` (default) or ``"multiplicative"``.
	orient_from_weights:
		If ``True``, resolve 2-cycles by keeping only the direction with the
		larger absolute weight.  Default ``False``.
	top_k_edges:
		If set, keep the *k* edges with largest absolute weight regardless
		of threshold.  Overrides ``w_threshold``.
	max_iter:
		Maximum augmented Lagrangian outer iterations.
	h_tol:
		Acyclicity convergence tolerance.
	rho_max:
		Maximum augmented Lagrangian penalty coefficient.
	w_threshold:
		Weights with |W[i,j]| below this value are zeroed after optimisation.
		Ignored when ``top_k_edges`` is set.
	use_confidence_as_scale:
		If ``True``, use per-edge ``s.penalty_weight`` instead of
		``prior_scale × s.confidence``.  ``prior_scale`` is ignored in
		additive mode.

	Returns
	-------
	AlgorithmResult
		Standardised result with binary estimated adjacency matrix.
	"""
	if prior_scale < 0:
		raise ValueError("prior_scale must be non-negative.")
	if lambda1 < 0:
		raise ValueError("lambda1 must be non-negative.")
	if w_threshold < 0:
		raise ValueError("w_threshold must be non-negative.")
	if absent_penalty_scale < 0:
		raise ValueError("absent_penalty_scale must be non-negative.")
	if bayesian_update_eta < 0:
		raise ValueError("bayesian_update_eta must be non-negative.")
	if bayesian_update_freq < 1:
		raise ValueError("bayesian_update_freq must be >= 1.")
	if bayesian_confidence_min < 0:
		raise ValueError("bayesian_confidence_min must be non-negative.")
	if bayesian_confidence_max > 1.0:
		raise ValueError("bayesian_confidence_max must be <= 1.0.")
	if bayesian_confidence_min >= bayesian_confidence_max:
		raise ValueError("bayesian_confidence_min must be < bayesian_confidence_max.")

	X = dataset.data.to_numpy(dtype=float)

	inner_threshold = 0.0 if top_k_edges is not None else w_threshold

	W = _soft_prior_notears_linear(
		X=X,
		priors=priors,
		lambda1=lambda1,
		prior_scale=prior_scale,
		present_sharpness=present_sharpness,
		absent_penalty_scale=absent_penalty_scale,
		present_penalty_shape=present_penalty_shape,
		prior_penalty_mode=prior_penalty_mode,
		max_iter=max_iter,
		h_tol=h_tol,
		rho_max=rho_max,
		w_threshold=inner_threshold,
		skeleton_mask=skeleton_mask,
		use_confidence_as_scale=use_confidence_as_scale,
		bayesian_update_eta=bayesian_update_eta,
		bayesian_update_threshold=bayesian_update_threshold,
		bayesian_update_freq=bayesian_update_freq,
		bayesian_confidence_min=bayesian_confidence_min,
		bayesian_confidence_max=bayesian_confidence_max,
	)

	estimated_adj = _weights_to_adjacency(
		W, w_threshold=w_threshold,
		orient_from_weights=orient_from_weights,
		top_k_edges=top_k_edges,
	)

	return AlgorithmResult(
		algorithm="SoftPriorNOTEARS",
		estimated_adjacency=estimated_adj.T,  # CONVENTION FIX: emit [child, parent]
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
