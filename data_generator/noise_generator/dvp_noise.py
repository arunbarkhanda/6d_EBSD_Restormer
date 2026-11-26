#!/usr/bin/env python3
"""
De la Vallee Poussin (DVP) orientation noise for EBSD Euler maps.

Reference: Schaeben (1999), The de la Vallee Poussin standard orientation
density function. Halfwidth b is the kernel halfwidth defined by
cos^(2k)(b/2) = 0.5; the mean misorientation is slightly larger than b.
"""

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["add_dvp_noise", "halfwidth_to_kappa", "sample_dvp_vectorized"]


def halfwidth_to_kappa(halfwidth_deg):
    """DVP halfwidth (deg) -> kappa, from cos^(2k)(b/2) = 0.5."""
    b = np.deg2rad(halfwidth_deg)
    return np.log(0.5) / (2 * np.log(np.cos(b / 2)))


def sample_dvp_vectorized(n, kappa, rng, oversample=8):
    """Sample n DVP-distributed rotations as (x, y, z, w) quaternions.

    Angle density p(omega) ∝ cos^(2k)(omega/2) * sin^2(omega/2) on [0, pi],
    drawn by rejection sampling; axis drawn isotropically on S^2.
    """
    # Analytic peak of the density (c = cos^2(w/2) -> c^k(1-c), max at c=k/(k+1)).
    # Exact bound -> rejection stays unbiased at any batch size, no divide-by-zero.
    pdf_max = (kappa / (kappa + 1)) ** kappa / (kappa + 1)

    samples = []
    remaining = n
    while remaining > 0:
        batch = remaining * oversample
        omega = rng.uniform(0, np.pi, batch)
        pdf = np.cos(omega / 2) ** (2 * kappa) * np.sin(omega / 2) ** 2
        accepted = omega[rng.random(batch) < pdf / pdf_max][:remaining]
        samples.append(accepted)
        remaining -= len(accepted)
    omega = np.concatenate(samples)

    # Isotropic rotation axes (normalized Gaussian = uniform on S^2)
    axes = rng.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)

    # SciPy scalar-last convention: (x, y, z, w)
    return np.column_stack([axes * np.sin(omega / 2)[:, None], np.cos(omega / 2)])


def add_dvp_noise(euler_map, rng, halfwidth_deg=12.0):
    """Add isotropic DVP orientation noise to a Bunge ZXZ Euler map.

    euler_map : (H, W, 3) Euler angles in radians.
    rng       : numpy.random.Generator (required, for reproducibility).
    Returns   : (H, W, 3) float32 noisy map, clamped to canonical Bunge ranges.
    """
    euler_map = np.asarray(euler_map, dtype=np.float32)
    if euler_map.ndim != 3 or euler_map.shape[-1] != 3:
        raise ValueError(f"expected (H, W, 3), got {euler_map.shape}")

    H, W, _ = euler_map.shape
    n = H * W

    kappa = halfwidth_to_kappa(halfwidth_deg)
    q_noise = sample_dvp_vectorized(n, kappa, rng)

    R_clean = Rotation.from_euler("ZXZ", euler_map.reshape(n, 3))
    R_noise = Rotation.from_quat(q_noise)
    R_noisy = R_clean * R_noise                       # noise applied in body frame

    noisy = R_noisy.as_euler("ZXZ").reshape(H, W, 3).astype(np.float32)

    # Canonical Bunge ranges
    noisy[..., 0] %= 2 * np.pi                         # phi1 in [0, 2pi)
    noisy[..., 1] = np.clip(noisy[..., 1], 0, np.pi)   # Phi  in [0, pi]
    noisy[..., 2] %= 2 * np.pi                         # phi2 in [0, 2pi)
    return noisy
