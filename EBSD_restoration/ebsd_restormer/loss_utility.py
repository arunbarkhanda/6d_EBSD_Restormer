"""
loss_utility.py
---------------
Utilities for the training loss (losses.py) for EBSD 6D restoration.

losses.py imports these utilities and builds the three terms loss function
"""

import torch

# The crystal symmetry operators are defined once (numpy) in
# basic_scripts/symmetry_operators.py and reused here, so the training loss and
# the evaluation code (orientation_distance.py) share the identical group.
from basic_scripts.symmetry_operators import hexops, cubicops


# ======================================================================
# Crystal symmetry operators (proper rotations)
# ======================================================================

def hex_symmetry_operators() -> torch.Tensor:
    """The 12 proper rotations of the hexagonal point group (622), (12, 3, 3)."""
    return torch.tensor(hexops(), dtype=torch.float32)


def cubic_symmetry_operators() -> torch.Tensor:
    """The 24 proper rotations of the cubic point group (432), (24, 3, 3)."""
    return torch.tensor(cubicops(), dtype=torch.float32)


HEX_SYM_OPS = hex_symmetry_operators()
CUBIC_SYM_OPS = cubic_symmetry_operators()


# ======================================================================
# 6D -> rotation matrix (Gram-Schmidt, Zhou et al. 2019)
# ======================================================================
# Convention identical to basic_scripts/euler_conversion.sixd_to_matrix.

def sixd_to_matrix(sixd: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """(..., 6) -> (..., 3, 3) rotation matrices via Gram-Schmidt.

    The eps in each denominator guards a degenerate patch (zero-norm or
    parallel columns) from producing a NaN that would kill a run.
    """
    a1 = sixd[..., 0:3]
    a2 = sixd[..., 3:6]
    b1 = a1 / (a1.norm(dim=-1, keepdim=True) + eps)
    a2_proj = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = a2_proj / (a2_proj.norm(dim=-1, keepdim=True) + eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)            # columns [b1, b2, b3]


def channels_to_matrix(x_chw: torch.Tensor) -> torch.Tensor:
    """(B, 6, H, W) network layout -> (B, H, W, 3, 3) rotation matrices."""
    x = x_chw.permute(0, 2, 3, 1).contiguous()          # (B, H, W, 6)
    return sixd_to_matrix(x)


# ======================================================================
# Symmetry-reduced Frobenius (chordal) distance for Training
# ======================================================================

def _resolve_ops(sym_ops, ref: torch.Tensor) -> torch.Tensor:
    if sym_ops is None:
        sym_ops = HEX_SYM_OPS
    return sym_ops.to(device=ref.device, dtype=ref.dtype)


def sym_sq_frobenius(R1: torch.Tensor,
                     R2: torch.Tensor,
                     sym_ops: torch.Tensor = None) -> torch.Tensor:
    
    sym_ops = _resolve_ops(sym_ops, R1)
    R2_sym = torch.einsum("sij,...jk->...sik", sym_ops, R2)     

    tr = (R1.unsqueeze(-3) * R2_sym).sum(dim=(-2, -1))          
    tr_max = tr.max(dim=-1).values                             
    return (6.0 - 2.0 * tr_max).clamp_min(0.0)

def sym_frobenius(R1: torch.Tensor,
                  R2: torch.Tensor,
                  sym_ops: torch.Tensor = None,
                  eps: float = 1e-12) -> torch.Tensor:
    """Per-pixel  d = min_S || R1 - S R2 ||_F  (non-squared frobenius (chordal) distance).

    sqrt of ``sym_sq_frobenius`` with an eps so the gradient is finite at
    d = 0.
    """
    return torch.sqrt(sym_sq_frobenius(R1, R2, sym_ops) + eps)


# ======================================================================
# Metric for Validation: mean disorientation angle (degrees), symmetry-reduced
# ======================================================================

@torch.no_grad()
def mean_disorientation_deg(pred_sixd: torch.Tensor,
                            target_sixd: torch.Tensor,
                            sym_ops: torch.Tensor = None,
                            weight: torch.Tensor = None) -> torch.Tensor:
    """Mean symmetry-reduced disorientation angle (degrees) between two 6D maps.

    Reuses the chordal distance d = min_S ||Rp - S Rg||_F (``sym_sq_frobenius``)
    and the identity d = 2*sqrt(2)*sin(theta/2) to recover the geodesic angle
    theta. This is the human-readable restoration-quality metric (the loss keeps
    the same distance squared for smooth gradients; this reports it as an angle).

    Parameters
    ----------
    pred_sixd, target_sixd : (B, 6, H, W) network-layout 6D maps.
    sym_ops : (Nsym, 3, 3) symmetry operators; default hexagonal (HEX_SYM_OPS).
    weight  : (B, H, W) optional 0/1 selector to restrict the average to a
              subset of pixels (e.g. the missing region). None = all pixels.
    """
    sym_ops = _resolve_ops(sym_ops, pred_sixd)
    Rp = channels_to_matrix(pred_sixd)
    Rg = channels_to_matrix(target_sixd)
    d = sym_sq_frobenius(Rp, Rg, sym_ops).clamp_min(0.0).sqrt()          # chordal
    theta = torch.rad2deg(
        2.0 * torch.arcsin((d / (2.0 * 2.0 ** 0.5)).clamp(0.0, 1.0)))    # geodesic, deg
    if weight is None:
        return theta.mean()
    w = weight.to(theta.dtype)
    return (theta * w).sum() / w.sum().clamp_min(1.0)
