"""
basic_scripts
=============
Shared numpy orientation utilities for EBSD: Euler / 6D / matrix conversions
(euler_conversion), crystal symmetry operators (symmetry_operators), and
symmetry-reduced distances (orientation_distance).

This file makes the folder an importable package, so code elsewhere in the repo
can use, from the repo root:

    from basic_scripts.euler_conversion import euler_to_6d
    from basic_scripts.symmetry_operators import hexops

instead of manipulating sys.path.
"""
