"""NOTEARS: linear continuous optimisation for DAG learning.

Implements the linear NOTEARS algorithm from:

    Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018).
    DAGs with NO TEARS: Continuous Optimization for Structure Learning.
    NeurIPS 2018.

The key idea is to reformulate the acyclicity constraint as a smooth,
differentiable function h(W) = tr(exp(W ∘ W)) − d = 0, enabling
unconstrained optimisation via an augmented Lagrangian method.

Linear SEM assumed: X = X @ W^T + E, where W is the weighted adjacency matrix.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from src.generators.linear_gaussian import SyntheticDataset
from src.models.result import AlgorithmResult


# ---------------------------------------------------------------------------
# Core NOTEARS objective and acyclicity constraint
# ---------------------------------------------------------------------------

def _acyclicity(W: np.ndarray) -> float:
	"""h(W) = tr(expm(W ∘ W)) − d.  Zero iff W is a DAG."""
	d = W.shape[0]
	W_sq = W * W
	if np.any(W_sq > 50):
		return np.inf
	return float(np.trace(expm(W_sq)) - d)


def _acyclicity_grad(W: np.ndarray) -> np.ndarray:
	"""Gradient of h(W) w.r.t. W:  ∇h = (expm(W ∘ W))^T ∘ 2W."""
	W_sq = W * W
	if np.any(W_sq > 50):
		return np.full_like(W, np.nan)
	return expm(W_sq).T * (2.0 * W)


def _loss_and_grad(W: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray]:
	"""Least-squares loss and its gradient.

	loss = (1 / 2n) * ||X - X @ W^T||_F^2
	"""
	n = X.shape[0]
	residual = X - X @ W.T                    # (n, d)
	loss = 0.5 * np.sum(residual ** 2) / n
	grad = -X.T @ residual / n               # (d, d)
	return loss, grad


def _notears_linear(
	X: np.ndarray,
	lambda1: float,
	max_iter: int,
	h_tol: float,
	rho_max: float,
	w_threshold: float,
) -> np.ndarray:
	"""Augmented Lagrangian optimisation loop (internal).

	Solves:
		min  (1/2n)||X - X W^T||^2 + λ||W||_1
		s.t. h(W) = 0

	via the augmented Lagrangian:
		L_ρ(W, α) = f(W) + α·h(W) + (ρ/2)·h(W)^2
	"""
	n, d = X.shape
	W = np.random.default_rng(0).normal(0, 0.01 / max(d, 1), (d, d))
	np.fill_diagonal(W, 0.0)
	rho = 1.0
	alpha = 0.0   # dual variable
	h_prev = np.inf

	def _objective(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
		W_ = w_flat.reshape(d, d)
		loss, g_loss = _loss_and_grad(W_, X)
		# L1 regularisation via smooth approximation (already handled by
		# the optimiser using bounds on w+ and w−; see variable splitting below)
		h = _acyclicity(W_)
		g_h = _acyclicity_grad(W_)
		if not np.isfinite(h) or np.any(np.isnan(g_h)):
			return np.inf, np.zeros_like(w_flat)
		aug_lag = loss + (alpha + 0.5 * rho * h) * h
		g_aug_lag = g_loss + (alpha + rho * h) * g_h
		g_norm = np.linalg.norm(g_aug_lag)
		if g_norm > 1e3:
			g_aug_lag *= 1e3 / g_norm
		return aug_lag, g_aug_lag.ravel()

	for _ in range(max_iter):
		# Inner minimisation: minimise L_ρ w.r.t. W with L1 via variable
		# splitting: W = W+ − W−, both ≥ 0.
		# Concatenate [W+, W−] into a 2*d^2 vector.
		w_pos_neg_init = np.concatenate([
			np.maximum(W, 0).ravel(),
			np.maximum(-W, 0).ravel(),
		])
		bounds = [(0.0, None)] * (2 * d * d)

		def _obj_split(w_pos_neg: np.ndarray) -> tuple[float, np.ndarray]:
			w_pos = w_pos_neg[:d * d].reshape(d, d)
			w_neg = w_pos_neg[d * d:].reshape(d, d)
			W_ = w_pos - w_neg
			# Zero diagonal (no self-loops)
			np.fill_diagonal(W_, 0.0)
			val, g = _objective(W_.ravel())
			# L1 penalty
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

	# Threshold small weights to zero
	W[np.abs(W) < w_threshold] = 0.0
	return W


def _weights_to_adjacency(
	W: np.ndarray,
	w_threshold: float = 0.0,
	orient_from_weights: bool = False,
	top_k_edges: int | None = None,
) -> np.ndarray:
	"""Convert weight matrix to binary adjacency.

	When ``top_k_edges`` is set, the *k* edges with largest absolute weight
	are retained (global threshold is ignored).  Otherwise standard
	thresholding at ``w_threshold`` is used.

	When ``orient_from_weights=True``, for each unordered pair (i,j) the
	direction with the larger absolute weight is chosen, preventing 2-cycles.
	"""
	d = W.shape[0]

	if top_k_edges is not None:
		flat_idx = np.argsort(np.abs(W).ravel())[::-1]
		adj = np.zeros((d, d), dtype=int)
		for idx in flat_idx[:top_k_edges]:
			i, j = divmod(idx, d)
			if i != j:
				adj[i, j] = 1
		return adj

	thresh = (np.abs(W) > w_threshold).astype(int)
	if orient_from_weights:
		adj = np.zeros((d, d), dtype=int)
		for i in range(d):
			for j in range(i + 1, d):
				if thresh[i, j] or thresh[j, i]:
					if abs(W[i, j]) >= abs(W[j, i]):
						adj[i, j] = 1
					else:
						adj[j, i] = 1
		return adj
	return thresh


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------

def run_notears(
	dataset: SyntheticDataset,
	lambda1: float = 0.1,
	max_iter: int = 100,
	h_tol: float = 1e-8,
	rho_max: float = 1e16,
	w_threshold: float = 0.3,
	orient_from_weights: bool = False,
	top_k_edges: int | None = None,
) -> AlgorithmResult:
	"""Run linear NOTEARS on a pre-generated dataset.

	Parameters
	----------
	dataset:
		A ``SyntheticDataset`` — clean or noise-injected.
	lambda1:
		L1 regularisation coefficient.  Higher values → sparser graphs.
	max_iter:
		Maximum number of augmented Lagrangian outer iterations.
	h_tol:
		Convergence tolerance for the acyclicity constraint h(W).  The
		algorithm stops early once h(W) ≤ h_tol.
	rho_max:
		Maximum value for the penalty parameter ρ in the augmented Lagrangian.
	w_threshold:
		Edge weights with absolute value below this threshold are zeroed out
		after optimisation to produce a sparse binary graph.  Ignored when
		``top_k_edges`` is set.
	orient_from_weights:
		If ``True``, for each pair (i,j) the direction with the larger
		absolute weight is chosen, preventing 2-cycles in the estimated
		adjacency matrix.  If ``False`` (default), standard thresholding
		is used.
	top_k_edges:
		If set, keep the *k* edges with largest absolute weight regardless
		of threshold.  Overrides ``w_threshold``.

	Returns
	-------
	AlgorithmResult
		Standardised result with binary estimated adjacency matrix.  An edge
		i → j is inferred when |W[i, j]| > ``w_threshold`` after thresholding.
	"""
	if lambda1 < 0:
		raise ValueError("lambda1 must be non-negative.")
	if w_threshold < 0:
		raise ValueError("w_threshold must be non-negative.")

	X = dataset.data.to_numpy(dtype=float)

	# When top_k_edges is used, keep all weights (threshold=0) so the
	# top-k ranking has the full distribution to choose from.
	inner_threshold = 0.0 if top_k_edges is not None else w_threshold

	W = _notears_linear(
		X=X,
		lambda1=lambda1,
		max_iter=max_iter,
		h_tol=h_tol,
		rho_max=rho_max,
		w_threshold=inner_threshold,
	)

	estimated_adj = _weights_to_adjacency(
		W, w_threshold=w_threshold,
		orient_from_weights=orient_from_weights,
		top_k_edges=top_k_edges,
	)

	return AlgorithmResult(
		algorithm="NOTEARS",
		estimated_adjacency=estimated_adj.T,  # CONVENTION FIX: emit [child, parent]
		true_adjacency=dataset.adjacency,
		data=dataset.data,
		node_names=dataset.node_names,
	)
