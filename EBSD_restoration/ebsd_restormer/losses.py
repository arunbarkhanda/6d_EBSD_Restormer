"""
The combined training loss for EBSD 6D restoration, written as three
explicit terms:

    loss = term1 + lambda1 * term2 + lambda2 * term3
         = L_obs  + lambda1 * L_alpha + lambda2 * L_inpaint

where
    term1 = L_obs      : data fidelity on the OBSERVED pixels          (weight 1)
    term2 = L_alpha    : symmetry-aware edge-weighted TV regulariser   (weight lambda1)
    term3 = L_inpaint  : data fidelity on the MISSING/inpainted pixels (weight lambda2)

* Mask convention:
    mask == 1  ->  MISSING / unindexed pixel
    mask == 0  ->  observed pixel
"""

from __future__ import annotations

import torch

from .loss_utility import (
    channels_to_matrix,
    _resolve_ops,
    sym_sq_frobenius,
    sym_frobenius,
)


# ======================================================================
# The three terms (each takes rotation matrices R_pred / R_gt)
# ======================================================================

def _masked_mean_sqdist(R_pred, R_gt, weight, sym_ops):
    """(1/sum w) * sum_pixels w * min_S ||R_pred - S R_gt||_F^2 -- a fidelity term.

    ``weight`` is a per-pixel 0/1 selector (B, H, W). Empty region -> 0.
    """
    per_pixel = sym_sq_frobenius(R_pred, R_gt, sym_ops)          # (B, H, W)
    w = weight.to(per_pixel.dtype)
    return (per_pixel * w).sum() / w.sum().clamp_min(1.0)


def term1_observed_fidelity(R_pred, R_gt, missing_mask, sym_ops=None):
    """Term 1 -- data fidelity on the OBSERVED pixels."""
    sym_ops = _resolve_ops(sym_ops, R_pred)
    observed = 1.0 - missing_mask.to(R_pred.dtype) #  (because missing_mask == 0)
    return _masked_mean_sqdist(R_pred, R_gt, observed, sym_ops)


def term2_regularization(R_pred, R_noisy, sym_ops=None, tau=0.15, eps=1e-6):
    """
    Term 2 -- edge-weighted symmetry-aware TV.

    L_alpha = mean over 4-neighbour pairs of  alpha * d_pred, where
        d_pred = min_S || R_pred_i - S R_pred_k ||_F     (penalty, from PREDICTION)
        alpha  = exp( - min_S ||R_noisy_i - S R_noisy_k||_F / tau )
                                                          (edge weight, from NOISY input)
    """
    if tau <= 0:
        raise ValueError("tau must be positive.")

    sym_ops = _resolve_ops(sym_ops, R_pred)

    # penalty distances on the PREDICTION (carry gradient)
    d_right = sym_frobenius(R_pred[:, :, :-1], R_pred[:, :, 1:], sym_ops, eps=eps * eps)
    d_down = sym_frobenius(R_pred[:, :-1, :], R_pred[:, 1:, :], sym_ops, eps=eps * eps)

    # Fixed edge weights computed from the noisy input.
    with torch.no_grad():

        noisy_right = sym_frobenius(R_noisy[:, :, :-1], R_noisy[:, :, 1:], sym_ops, eps=eps**2)
        noisy_down = sym_frobenius(R_noisy[:, :-1, :], R_noisy[:, 1:, :], sym_ops, eps=eps**2)

        alpha_right = torch.exp(-noisy_right / tau)
        alpha_down = torch.exp(-noisy_down / tau)

    total = (alpha_right * d_right).sum() + (alpha_down * d_down).sum()
    n_edges = d_right.numel() + d_down.numel()
    return total / max(n_edges, 1)


def term2_regularization_precomputed(R_pred, alpha_right, alpha_down,
                                     sym_ops=None, eps=1e-6):
    """Term 2 with PRECOMPUTED edge weights (from compute_alpha.py).

    Identical to ``term2_regularization`` except the edge weights ``alpha`` are
    supplied per patch instead of being recomputed from the noisy input each
    step.  The penalty distances still come from the PREDICTION (carry gradient);
    only the fixed weights are loaded.

        alpha_right : (B, H, W-1)   weight for horizontal neighbour pairs
        alpha_down  : (B, H-1, W)   weight for vertical   neighbour pairs

    These shapes/convention match ``neighbour_distances`` in
    ``data_generator/compute_alpha.py`` and the slicing
    below, so the result equals the on-the-fly term with the same alpha.
    """
    sym_ops = _resolve_ops(sym_ops, R_pred)

    # penalty distances on the PREDICTION (carry gradient)
    d_right = sym_frobenius(R_pred[:, :, :-1], R_pred[:, :, 1:], sym_ops, eps=eps * eps)
    d_down = sym_frobenius(R_pred[:, :-1, :], R_pred[:, 1:, :], sym_ops, eps=eps * eps)

    a_right = alpha_right.to(d_right.dtype)
    a_down = alpha_down.to(d_down.dtype)

    total = (a_right * d_right).sum() + (a_down * d_down).sum()
    n_edges = d_right.numel() + d_down.numel()
    return total / max(n_edges, 1)


def term3_inpainting_fidelity(R_pred, R_gt, missing_mask, sym_ops=None):
    """Term 3 -- data fidelity on the MISSING/inpainted pixels (missing_mask == 1): L_inpaint."""
    sym_ops = _resolve_ops(sym_ops, R_pred)
    missing = missing_mask.to(R_pred.dtype)
    return _masked_mean_sqdist(R_pred, R_gt, missing, sym_ops)


# ======================================================================
# Combined loss:  term1 + lambda1 * term2 + lambda2 * term3
# ======================================================================

def three_term_loss(pred_sixd: torch.Tensor,
                    target_sixd: torch.Tensor,
                    mask: torch.Tensor = None,
                    noisy_sixd: torch.Tensor = None,
                    sym_ops: torch.Tensor = None,
                    lambda1: float = 1e-2,
                    lambda2: float = 1.0,
                    tau: float = 0.15,
                    tv_eps: float = 1e-6,
                    alpha_right: torch.Tensor = None,
                    alpha_down: torch.Tensor = None,
                    return_components: bool = False):
    """Symmetry-aware three-term loss for EBSD 6D restoration.

        loss = term1 + lambda1 * term2 + lambda2 * term3
             = L_obs  + lambda1 * L_alpha + lambda2 * L_inpaint

    Term 2 edge weights:
        * If ``alpha_right`` and ``alpha_down`` are given (precomputed by
          data_generator/compute_alpha.py and loaded per patch), they are used
          directly -- the per-patch, Method-B calibrated weights.
        * Otherwise alpha is recomputed on the fly from ``noisy_sixd`` using the
          scalar ``tau`` (original behaviour, unchanged).
    """
    sym_ops = _resolve_ops(sym_ops, pred_sixd)

    R_pred = channels_to_matrix(pred_sixd)
    R_gt = channels_to_matrix(target_sixd)
    # edge weight alpha comes from the NOISY input.

    R_noisy = channels_to_matrix(noisy_sixd) if noisy_sixd is not None else R_pred

    B, H, W = R_pred.shape[:3]
    if mask is None:
        missing = R_pred.new_zeros((B, H, W))
    else:
        missing = mask
        if missing.dim() == 4:
            missing = missing[:, 0]
        missing = missing.to(R_pred.dtype)

    use_precomputed = alpha_right is not None and alpha_down is not None
    term1 = term1_observed_fidelity(R_pred, R_gt, missing, sym_ops)
    if lambda1 == 0.0:
        term2 = R_pred.new_zeros(())
    elif use_precomputed:
        term2 = term2_regularization_precomputed(
            R_pred, alpha_right, alpha_down, sym_ops, eps=tv_eps)
    else:
        term2 = term2_regularization(R_pred, R_noisy, sym_ops, tau=tau, eps=tv_eps)
    term3 = term3_inpainting_fidelity(R_pred, R_gt, missing, sym_ops)

    total = term1 + lambda1 * term2 + lambda2 * term3

    if return_components:
        comps = {
            "L_obs": term1.detach(),        # term1
            "L_alpha": term2.detach(),      # term2
            "L_inpaint": term3.detach(),    # term3
            "w_term2": (lambda1 * term2).detach(),
            "w_term3": (lambda2 * term3).detach(),
        }
        return total, comps
    return total
