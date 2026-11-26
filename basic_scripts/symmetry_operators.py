"""
Proper crystal-symmetry rotation matrices.

    hexops()   -> 12 hexagonal operators
    cubicops() -> 24 cubic operators
"""
import itertools

import numpy as np


def hexops():
    """Return the 12 hexagonal proper rotations as an array (12, 3, 3)."""
    operators = []
    # Six rotations about the c-axis: 0, 60, ..., 300 degrees.
    for k in range(6):
        theta = k * np.pi / 3
        c, s = np.cos(theta), np.sin(theta)
        operators.append([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1],
        ])
    # Six 180-degree rotations about in-plane axes:
    # axis angles 0, 30, ..., 150 degrees.
    for k in range(6):
        two_alpha = k * np.pi / 3
        c, s = np.cos(two_alpha), np.sin(two_alpha)
        operators.append([
            [c,  s,  0],
            [s, -c,  0],
            [0,  0, -1],
        ])
    return np.asarray(operators, dtype=np.float64)


def cubicops():
    """Return the 24 cubic proper rotations as an array (24, 3, 3)."""
    operators = []
    for permutation in itertools.permutations(range(3)):
        P = np.eye(3)[list(permutation)]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            R = P * np.asarray(signs)
            if np.linalg.det(R) > 0:
                operators.append(R)
    return np.asarray(operators, dtype=np.float64)
