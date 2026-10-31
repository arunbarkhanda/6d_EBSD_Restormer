#!/usr/bin/env python3
"""
Missing-data ("unindexed") degradations for EBSD Euler maps.

    1. add_unindexed_pixels    - random zeros anywhere
    2. add_boundary_zeros      - zeros on grain boundaries
    3. add_square_dropouts     - square zero-patches
    4. add_unindexed_strips    - straight H / V / diagonal strips of a width

    add_missing_data           - applies all four, returns ONE combined mask
                                                             
MASK CONVENTION  (binary, dtype=bool):
    True  / 1  =  pixel is MISSING  (a hole to fill in)
    False / 0  =  pixel is PRESENT / valid (trust it)

"""

import numpy as np

__all__ = [
    "add_unindexed_pixels",
    "add_boundary_zeros",
    "add_square_dropouts",
    "add_unindexed_strips",
    "add_missing_data",
    "grain_boundary_mask",
]


def _check(euler_map):
    euler_map = np.asarray(euler_map, dtype=np.float32)
    if euler_map.ndim != 3 or euler_map.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3), got {euler_map.shape}")
    return euler_map


# ---------------------------------------------------------------------------
# 1) Random unindexed pixels (zeros anywhere)
# ---------------------------------------------------------------------------

def add_unindexed_pixels(euler_map, rng, fraction=0.05):
    """Set a random fraction of pixels to zero (unindexed / missing).
    """
    out = _check(euler_map).copy()
    H, W, _ = out.shape
    mask = rng.random((H, W)) < fraction
    out[mask] = 0.0
    return out, mask


# ---------------------------------------------------------------------------
# 2) Grain-boundary zeros
# ---------------------------------------------------------------------------

def grain_boundary_mask(euler_map, boundary_angle_deg=5.0):
    """Boolean (H, W) mask of grain-boundary pixels.

    A pixel is a boundary pixel if the (angle-wrapped) L2 difference of its
    Euler triple from any 4-neighbour exceeds the threshold. Cheap Euler-space
    proxy for disorientation.
    """
    euler_map = _check(euler_map)
    H, W, _ = euler_map.shape
    thr = np.deg2rad(boundary_angle_deg)

    def ang_gap(a, b):
        return np.mod(a - b + np.pi, 2 * np.pi) - np.pi

    boundary = np.zeros((H, W), dtype=bool)
    for axis in (0, 1):
        a = np.take(euler_map, range(0, euler_map.shape[axis] - 1), axis=axis)
        b = np.take(euler_map, range(1, euler_map.shape[axis]),     axis=axis)
        diff = np.sqrt(np.sum(ang_gap(a, b) ** 2, axis=-1))
        edge = diff > thr
        if axis == 0:
            boundary[:-1, :] |= edge
            boundary[1:,  :] |= edge
        else:
            boundary[:, :-1] |= edge
            boundary[:, 1:]  |= edge
    return boundary


def add_boundary_zeros(euler_map, rng, fraction=0.5, boundary_angle_deg=5.0):
    """Zero out a random fraction of grain-boundary pixels.
    """
    out = _check(euler_map).copy()
    H, W, _ = out.shape
    boundary = grain_boundary_mask(out, boundary_angle_deg)
    mask = (rng.random((H, W)) < fraction) & boundary
    out[mask] = 0.0
    return out, mask


# ---------------------------------------------------------------------------
# 3) Square dropouts
# ---------------------------------------------------------------------------

def add_square_dropouts(euler_map, rng, num_squares=10, width=15,
                        allow_clip=False):
    """Zero out ``num_squares`` square patches of side ``width``.
    """
    out = _check(euler_map).copy()
    H, W, _ = out.shape
    mask = np.zeros((H, W), dtype=bool)

    if num_squares <= 0 or width <= 0:
        return out, mask

    if allow_clip:
        rows = rng.integers(0, H, size=num_squares)
        cols = rng.integers(0, W, size=num_squares)
    else:
        rows = rng.integers(0, max(1, H - width + 1), size=num_squares)
        cols = rng.integers(0, max(1, W - width + 1), size=num_squares)

    for r, c in zip(rows, cols):
        out[r:r + width, c:c + width] = 0.0
        mask[r:r + width, c:c + width] = True
    return out, mask


# ---------------------------------------------------------------------------
# 4) Unindexed strips (horizontal / vertical / diagonal bands)
# ---------------------------------------------------------------------------

_STRIP_KINDS = ("horizontal", "vertical", "diagonal")


def add_unindexed_strips(euler_map, rng, num_strips=3, width=5,
                         orientation="random"):
    """Zero out straight strips (bands) of a given width.
    """
    out = _check(euler_map).copy()
    H, W, _ = out.shape
    mask = np.zeros((H, W), dtype=bool)

    if num_strips <= 0 or width <= 0:
        return out, mask

    if orientation not in _STRIP_KINDS + ("random",):
        raise ValueError(f"orientation must be one of "
                         f"{_STRIP_KINDS + ('random',)}, got {orientation!r}")

    ii, jj = np.indices((H, W))

    for _ in range(num_strips):
        kind = (rng.choice(_STRIP_KINDS) if orientation == "random"
                else orientation)

        if kind == "horizontal":
            r = int(rng.integers(0, max(1, H)))
            band = (ii >= r) & (ii < r + width)
        elif kind == "vertical":
            c = int(rng.integers(0, max(1, W)))
            band = (jj >= c) & (jj < c + width)
        else:  # diagonal
            if rng.random() < 0.5:
                d = ii - jj                      # '\' diagonal (constant i-j)
            else:
                d = ii + jj                      # '/' diagonal (constant i+j)
            lo = int(rng.integers(d.min(), d.max() + 1))
            band = (d >= lo) & (d < lo + width)  # width diagonal levels

        out[band] = 0.0
        mask |= band

    return out, mask

# ---------------------------------------------------------------------------
# Combined: apply all four, return ONE merged mask
# ---------------------------------------------------------------------------

def add_missing_data(euler_map, rng,
                     unindexed_frac=0.05,
                     boundary_frac=0.0, boundary_angle_deg=5.0,
                     num_squares=0, square_width=0, allow_clip=False,
                     num_strips=0, strip_width=0, strip_orientation="random"):
    """Apply the missing-data degradations together, merged into one mask.

    Any component is disabled by leaving its count/fraction at 0. All zeroed
    pixels are merged into a single binary mask (True = missing), which is the
    mask you feed to the network's validity channel.

    Parameters
    ----------
    euler_map         : (H, W, 3) Bunge ZXZ Euler angles, radians.
    rng               : numpy.random.Generator (required; one shared stream).
    unindexed_frac    : fraction of pixels zeroed anywhere.
    boundary_frac     : fraction of grain-boundary pixels zeroed.
    boundary_angle_deg: boundary detection threshold (degrees).
    num_squares       : number of square dropouts.
    square_width      : side length of each square (pixels).
    allow_clip        : allow squares to clip the map border.
    num_strips        : number of unindexed strips.
    strip_width       : strip thickness (pixels).
    strip_orientation : 'horizontal' | 'vertical' | 'diagonal' | 'random'.

    Returns
    -------
    out  : (H, W, 3) float32 map with all missing pixels zeroed.
    mask : (H, W) bool, the OR of all degradation masks (True = missing).
    """
    out = _check(euler_map).copy()
    H, W, _ = out.shape
    mask = np.zeros((H, W), dtype=bool)

    # Order: boundary zeros -> random pixels -> squares -> strips.
    # Boundary zeros run FIRST so grain-boundary detection sees the pristine
    # input; running it after the other dropouts would let their zeroed pixels
    # masquerade as spurious grain boundaries.
    out, m1 = add_boundary_zeros(out, rng, boundary_frac, boundary_angle_deg)
    mask |= m1

    out, m2 = add_unindexed_pixels(out, rng, unindexed_frac)
    mask |= m2

    out, m3 = add_square_dropouts(out, rng, num_squares, square_width,
                                  allow_clip)
    mask |= m3

    out, m4 = add_unindexed_strips(out, rng, num_strips, strip_width,
                                   strip_orientation)
    mask |= m4

    return out, mask
