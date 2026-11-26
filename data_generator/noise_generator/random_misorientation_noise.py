#!/usr/bin/env python3
"""
Random-misorientation ("misindexed pixel") noise for EBSD Euler maps.

Replaces a random fraction of pixels with random orientations on SO(3).

The corrupted pixels are NOT missing, they contain valid-looking
but incorrect orientations.

"""
import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["add_random_misorientation"]


def add_random_misorientation(euler_map, rng, fraction=0.20):
    """Replace a random fraction of pixels with random orientations.

    Parameters
    ----------
    euler_map : (H, W, 3) array
        Bunge ZXZ Euler angles in radians.
    rng : numpy.random.Generator
        Shared random-number generator.
    fraction : float
        Probability that each pixel is replaced.

    Returns
    -------
    out : (H, W, 3) float32 array
        Euler map with randomly misoriented pixels.
    """
    euler_map = np.asarray(euler_map, dtype=np.float32)
    if euler_map.ndim != 3 or euler_map.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3), got {euler_map.shape}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")

    out = euler_map.copy()
    H, W, _ = out.shape

    # Select pixels to misorient.
    selected = rng.random((H, W)) < fraction
    n = int(selected.sum())
    if n > 0:
        # Haar-uniform random orientations on SO(3).
        euler_random = Rotation.random(
            n, random_state=rng
        ).as_euler("ZXZ")
        # Put phi1 and phi2 in [0, 2*pi).
        euler_random[:, 0] %= 2 * np.pi
        euler_random[:, 2] %= 2 * np.pi
        out[selected] = euler_random.astype(np.float32)

    # Canonical Bunge ranges (no-op for untouched pixels)
    out[..., 0] = np.mod(out[..., 0], 2 * np.pi)   # phi1 in [0, 2pi)
    out[..., 1] = np.clip(out[..., 1], 0, np.pi)   # Phi  in [0, pi]
    out[..., 2] = np.mod(out[..., 2], 2 * np.pi)   # phi2 in [0, 2pi)

    return out
