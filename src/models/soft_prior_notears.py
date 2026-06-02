"""Soft-prior-augmented NOTEARS for causal discovery.

Extends the linear NOTEARS objective with a differentiable prior penalty term:

    S_total(W) = loss(W) + acyclicity_term(W) + Σ_{(i,j)∈P} λ_ij · penalty_ij(W)

where:

* For **present** priors (prior claims edge i→j exists):
      penalty_ij(W) = exp(−α · W[i,j]²)
  This is high (≈ 1) when |W[i,j]| ≈ 0 (edge absent) and decays toward 0 as
  the edge weight grows.  It acts as a soft attraction toward non-zero weights.

* For **absent** priors (prior claims edge i→j is absent):
      penalty_ij(W) = W[i,j]²
  This is 0 when W[i,j] = 0 and increases with edge strength, penalising the
  optimiser for placing weight on forbidden edges.

Both penalties are smooth and provide analytic gradients, allowing seamless
integration into the augmented Lagrangian loop inherited from NOTEARS.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from src.generators.linear_gaussian import SyntheticDataset
from src.generators.prior_knowledge import PriorKnowledgeSet
from src.models.result import AlgorithmResult


# ---------------------------------------------------------------------------
# Prior penalty (continuous / differentiable)
# ---------------------------------------------------------------------------

def _prior_penalty_and_grad(
	W: np.ndarray,
	priors: PriorKnowledgeSet,
	present_sharpness: float,
) -> tuple[float, np.ndarray]:
	"""Compute the total soft-prior penalty and its gradient w.r.t. W.

	Parameters
	----------
	W:
		Current weight matrix (d × d).
	priors:
		Prior knowledge set produced by ``generate_prior_knowledge``.
	present_sharpness:
		α in exp(−α · W[i,j]²) for "present" priors.  Higher values make
		the attraction to non-zero weights sharper.

	Returns
	-------
	tuple[float, np.ndarray]
		(penalty_value, gradient matrix of same shape as W).
	"""
	penalty = 0.0
	grad = np.zeros_like(W)

	for s in priors.statements:
		i, j, lam = s.i, s.j, s.confidence
		w_ij = W[i, j]
		if s.edge_present:
			# penalty = λ · exp(−α · w²)
			# gradient w.r.t. w_ij = −2αλ · w · exp(−α · w²)
			exp_term = np.exp(-present_sharpness * w_ij ** 2)
			penalty += lam * exp_term
			grad[i, j] += -2.0 * present_sharpness * lam * w_ij * exp_term
		else:
			# penalty = λ · w²
			# gradient w.r.t. w_ij = 2λ · w
			penalty += lam * w_ij ** 2
			grad[i, j] += 2.0 * lam * w_ij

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
	max_iter: int,
	h_tol: float,
	rho_max: float,
	w_threshold: float,
) -> np.ndarray:
	"""Augmented Lagrangian loop with soft prior penalty (internal)."""
	n, d = X.shape
	W = np.random.default_rng(0).normal(0, 0.01 / max(d, 1), (d, d))
	np.fill_diagonal(W, 0.0)
	rho = 1.0
	alpha = 0.0
	h_prev = np.inf

	def _objective(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
		W_ = w_flat.reshape(d, d)
		loss, g_loss = _loss_and_grad(W_, X)
		h = _acyclicity(W_)
		g_h = _acyclicity_grad(W_)
		if not np.isfinite(h) or np.any(np.isnan(g_h)):
			return np.inf, np.zeros_like(w_flat)
		prior_pen, g_prior = _prior_penalty_and_grad(W_, priors, present_sharpness)
		# Scale prior penalty so it is comparable in magnitude to the data loss.
		aug_lag = (
			loss
			+ (alpha + 0.5 * rho * h) * h
			+ prior_scale * prior_pen
		)
		g_aug_lag = g_loss + (alpha + rho * h) * g_h + prior_scale * g_prior
		g_norm = np.linalg.norm(g_aug_lag)
		if g_norm > 1e3:
			g_aug_lag *= 1e3 / g_norm
		return aug_lag, g_aug_lag.ravel()

	for _ in range(max_iter):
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

		h = _acyclicity(W)
		if h <= h_tol:
			break
		if h > 0.25 * h_prev:
			rho = min(rho * 10.0, rho_max)
		alpha += rho * h
		h_prev = h

	W[np.abs(W) < w_threshold] = 0.0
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
	max_iter: int = 100,
	h_tol: float = 1e-8,
	rho_max: float = 1e16,
	w_threshold: float = 0.3,
) -> AlgorithmResult:
	"""Run soft-prior-augmented NOTEARS on a pre-generated dataset.

	The objective is:

	    min  (1/2n)||X − X W^T||² + λ₁||W||₁
	         + prior_scale · Σ_{(i,j)∈P} λ_ij · penalty_ij(W)
	    s.t. h(W) = 0

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	priors:
		``PriorKnowledgeSet`` from ``generate_prior_knowledge``.  Only nodes
		whose indices fall within ``[0, n_nodes)`` are used.
	lambda1:
		L1 sparsity regularisation on W (same role as in standard NOTEARS).
	prior_scale:
		Global multiplier for the entire prior penalty term.  Acts as an
		overall dial between pure-data (0) and fully prior-guided (large)
		regimes.  Set to 0 to recover standard NOTEARS.
	present_sharpness:
		α in the "present" prior penalty exp(−α · W[i,j]²).  Controls how
		quickly the attraction switches off as the edge weight grows.
	max_iter:
		Maximum augmented Lagrangian outer iterations.
	h_tol:
		Acyclicity convergence tolerance.
	rho_max:
		Maximum augmented Lagrangian penalty coefficient.
	w_threshold:
		Weights with |W[i,j]| below this value are zeroed after optimisation.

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

	X = dataset.data.to_numpy(dtype=float)

	W = _soft_prior_notears_linear(
		X=X,
		priors=priors,
		lambda1=lambda1,
		prior_scale=prior_scale,
		present_sharpness=present_sharpness,
		max_iter=max_iter,
		h_tol=h_tol,
		rho_max=rho_max,
		w_threshold=w_threshold,
	)

	estimated_adj = (np.abs(W) > 0).astype(int)

	return AlgorithmResult(
		algorithm="SoftPriorNOTEARS",
		estimated_adjacency=estimated_adj,
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
