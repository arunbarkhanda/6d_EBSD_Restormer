"""
Convert between Bunge Euler angles, orientation matrices, and the 6D rotation
representation used by the network.

Angles are in radians.

"""
import numpy as np


def euler_to_matrix(euler):
    """Bunge Euler angles (..., 3) -> orientation matrices (..., 3, 3)."""
    euler = np.asarray(euler, dtype=np.float64)
    if euler.shape[-1] != 3:
        raise ValueError(f"expected (..., 3), got {euler.shape}")
    phi1, Phi, phi2 = np.moveaxis(euler, -1, 0)
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(Phi), np.sin(Phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    g = np.empty(euler.shape[:-1] + (3, 3), dtype=np.float64)
    g[..., 0, 0] = c1 * c2 - s1 * s2 * c
    g[..., 0, 1] = s1 * c2 + c1 * s2 * c
    g[..., 0, 2] = s2 * s
    g[..., 1, 0] = -c1 * s2 - s1 * c2 * c
    g[..., 1, 1] = -s1 * s2 + c1 * c2 * c
    g[..., 1, 2] = c2 * s
    g[..., 2, 0] = s1 * s
    g[..., 2, 1] = -c1 * s
    g[..., 2, 2] = c
    return g


def matrix_to_euler(g):
    """Orientation matrices (..., 3, 3) -> Bunge Euler angles (..., 3)."""
    g = np.asarray(g, dtype=np.float64)
    if g.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3), got {g.shape}")
    Phi = np.arccos(np.clip(g[..., 2, 2], -1.0, 1.0))
    regular = np.sin(Phi) > 1e-7
    phi1 = np.arctan2(g[..., 2, 0], -g[..., 2, 1])
    phi2 = np.arctan2(g[..., 0, 2], g[..., 1, 2])
    # Gimbal-lock case: set phi2 = 0.
    phi1_gimbal = np.arctan2(g[..., 0, 1], g[..., 0, 0])
    phi1 = np.where(regular, phi1, phi1_gimbal)
    phi2 = np.where(regular, phi2, 0.0)
    phi1 %= 2 * np.pi
    phi2 %= 2 * np.pi
    return np.stack([phi1, Phi, phi2], axis=-1)


def matrix_to_6d(g):
    """Orientation matrices (..., 3, 3) -> 6D (..., 6)."""
    g = np.asarray(g, dtype=np.float64)
    if g.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3), got {g.shape}")
    return np.concatenate(
        [g[..., :, 0], g[..., :, 1]],
        axis=-1,
    ).astype(np.float32)


def sixd_to_matrix(sixd, eps=1e-12):
    """6D (..., 6) -> orientation matrices (..., 3, 3)."""
    sixd = np.asarray(sixd, dtype=np.float64)
    if sixd.shape[-1] != 6:
        raise ValueError(f"expected (..., 6), got {sixd.shape}")
    a1 = sixd[..., :3]
    a2 = sixd[..., 3:]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + eps)
    a2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 / (np.linalg.norm(a2, axis=-1, keepdims=True) + eps)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack([b1, b2, b3], axis=-1)


def euler_to_6d(euler):
    """Bunge Euler angles (..., 3) -> 6D (..., 6)."""
    return matrix_to_6d(euler_to_matrix(euler))


def sixd_to_euler(sixd):
    """6D (..., 6) -> Bunge Euler angles (..., 3)."""
    return matrix_to_euler(sixd_to_matrix(sixd))
