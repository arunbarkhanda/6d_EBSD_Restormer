"""
Symmetry-reduced orientation distances (chordal and disorientation angle)
between neighboring EBSD pixels. Use hexops() for hexagonal or cubicops()
for cubic symmetry.
"""

import numpy as np
from .euler_conversion import euler_to_matrix, sixd_to_matrix
from .symmetry_operators import hexops


def _as_matrix(o):
    """Convert an orientation to rotation matrices (..., 3, 3).
    Accepts matrices (..., 3, 3) as-is, 6D vectors (..., 6), or Bunge Euler angles (..., 3).
    """
    o = np.asarray(o, dtype=float)
    if o.shape[-2:] == (3, 3):
        return o
    if o.shape[-1] == 6:
        return sixd_to_matrix(o)
    if o.shape[-1] == 3:
        return euler_to_matrix(o)
    raise ValueError(
        f"expected matrices (..., 3, 3), 6D (..., 6), or Euler (..., 3); got {o.shape}")


def squared_frobenius_distance(Rp, Rq, S=None):
    """Symmetry-reduced *squared* Frobenius distance between two arrays of orientations.

    d^2 = min_S ||Rp - S Rq||_F^2 = 6 - 2 max_S tr(Rp^T S Rq)  (the trace identity
    ||Rp - S Rq||_F^2 = 6 - 2 tr(Rp^T S Rq); max trace = min distance).

    Parameters
    ----------
    Rp, Rq : ndarray, shape (..., 3, 3), (..., 6), or (..., 3)
        Orientation matrices, 6D representation, or Bunge Euler angles
        (radians) -- any is accepted and coerced to matrices.
    S : ndarray, shape (n_sym, 3, 3), optional
        Crystal symmetry rotation matrices. Defaults to hexagonal, hexops().

    Returns
    -------
    d2 : ndarray, shape (...)
        Minimum squared Frobenius distance over all symmetry operators.
    """
    if S is None:
        S = hexops()
    Rp, Rq = _as_matrix(Rp), _as_matrix(Rq)
    tr_max = np.full(Rp.shape[:-2], -np.inf, dtype=float)
    for sym in S:
        Rq_sym = sym @ Rq                                    # S R_q (broadcasts over pixels)
        trace = (Rp * Rq_sym).sum(axis=(-2, -1))             # tr(Rp^T S Rq)
        tr_max = np.maximum(tr_max, trace)                   # max trace = min distance
    return np.clip(6.0 - 2.0 * tr_max, 0.0, None)            # clip guards round-off < 0


def frobenius_distance(Rp, Rq, S=None):
    """Symmetry-reduced Frobenius distance:  d = min_S ||Rp - S Rq||_F.

    Square root of ``squared_frobenius_distance`` (same arguments). See that
    function for the trace identity and the parameter details.
    """
    return np.sqrt(squared_frobenius_distance(Rp, Rq, S))


def disorientation_angle(Rp, Rq, S=None, degrees=True):
    """Symmetry-reduced geodesic (disorientation) angle between orientation matrices.

    theta = min_S arccos( (tr(R_p^T S R_q) - 1) / 2 ), evaluated by looping over
    the symmetry operators and keeping the running maximum of cos(theta) (i.e.
    the smallest angle). This is the true rotation angle of the relative
    orientation, so it equals the disorientation reported in EBSD (unlike the
    chordal frobenius_distance, which is monotone in theta but not the angle itself).

    Parameters
    ----------
    Rp, Rq : ndarray, shape (..., 3, 3), (..., 6), or (..., 3)
        Orientation matrices, 6D representation, or Bunge Euler angles
        (radians) -- any is accepted and coerced to matrices.
    S : ndarray, shape (n_sym, 3, 3), optional
        Crystal symmetry rotation matrices. Defaults to hexagonal, hexops().
    degrees : bool, default True
        Return the angle in degrees; if False, in radians.

    Returns
    -------
    theta : ndarray, shape (...)
        Minimum geodesic angle over all symmetry operators.
    """
    if S is None:
        S = hexops()
    Rp, Rq = _as_matrix(Rp), _as_matrix(Rq)
    cos_max = np.full(Rp.shape[:-2], -np.inf, dtype=float)
    for sym in S:
        Rq_sym = sym @ Rq                                    # S R_q
        trace = (Rp * Rq_sym).sum(axis=(-2, -1))             # tr(R_p^T S R_q)
        cos_max = np.maximum(cos_max, (trace - 1.0) * 0.5)   # max cos = min angle
    theta = np.arccos(np.clip(cos_max, -1.0, 1.0))           # clip guards round-off
    return np.degrees(theta) if degrees else theta


def neigh(e, S=None):
    """All 4-neighbor symmetry-reduced distances over an EBSD map.

    Every horizontal + vertical neighbor pair is included, with no masking:
    all-zero (missing / unindexed) pixels are kept and contribute distances
    like any other pixel.

    Parameters
    ----------
    e : ndarray, shape (H, W, 3), (H, W, 6), or (H, W, 3, 3)
        Bunge Euler angle map (radians), 6D map, or a map of orientation
        matrices -- any is accepted and coerced to matrices.
    S : ndarray, shape (nsym, 3, 3), optional
        Crystal symmetry operators. Defaults to hexagonal, hexops().

    Returns
    -------
    d : ndarray, shape (n_pairs,)
        Distances for every horizontal + vertical neighbor pair.
    """
    if S is None:
        S = hexops()
    R = _as_matrix(e)
    dh = frobenius_distance(R[:, :-1], R[:, 1:], S)
    dv = frobenius_distance(R[:-1, :], R[1:, :], S)
    return np.concatenate([dh.ravel(), dv.ravel()])


# ---------------------------------------------------------------------------
# Map-level comparison metrics
# ---------------------------------------------------------------------------
# Compare two EBSD maps pixel by pixel and reduce the symmetry-reduced per-pixel
# distance to a single number. Each takes two maps o1, o2 -- rotation matrices
# (..., 3, 3), 6D (..., 6), or Bunge Euler angles (..., 3, radians); any is
# accepted and converted to matrices -- plus the symmetry operators S (defaults
# to hexagonal, hexops()). All pixels are included.

def mean_frobenius_distance(o1, o2, S=None):
    """Mean over all pixels of the symmetry-reduced chordal distance."""
    return float(frobenius_distance(o1, o2, S).mean())


def root_mean_squared_frobenius_distance(o1, o2, S=None):
    """Root-mean-square over all pixels of the symmetry-reduced chordal distance."""
    return float(np.sqrt((frobenius_distance(o1, o2, S) ** 2).mean()))


def mean_disorientation_angle(o1, o2, S=None, degrees=True):
    """Mean over all pixels of the symmetry-reduced disorientation angle."""
    return float(disorientation_angle(o1, o2, S, degrees).mean())


def root_mean_squared_disorientation_angle(o1, o2, S=None, degrees=True):
    """Root-mean-square over all pixels of the symmetry-reduced disorientation angle."""
    return float(np.sqrt((disorientation_angle(o1, o2, S, degrees) ** 2).mean()))
