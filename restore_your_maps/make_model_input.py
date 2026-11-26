#!/usr/bin/env python3
"""
Turn EBSD maps into model input for restore.py. Accepts three formats:

  .ctf  Oxford Instruments / HKL Channel Text File (Euler angles in degrees).
        Unindexed pixels are those with Phase = 0.
  .npy  one array (H, W, 3) of Bunge Euler angles in RADIANS.
        Unindexed pixels are those with all three angles exactly 0.
  .npz  an archive with the Euler map under 'noisy' (or 'euler'), in RADIANS,
        and optionally 'mask' (H, W), True = unindexed. Without 'mask',
        all-zero pixels are taken as unindexed. Other keys are ignored, so the
        test files from data_generator/preprocess_test_data.py work as they are.

For .npy / .npz in degrees, add --degrees.

Each input becomes <name>.npz in --out_dir with
    noisy  (H, W, 3) float32   Bunge Euler angles in radians; unindexed pixels = (0, 0, 0)
    mask   (H, W)    bool      True where the pixel is unindexed
    source             str     path of the input file (restore.py writes a restored
                               .ctf only when this is a .ctf)

.ctf layout: rows are ordered X fastest, so the map is (YCells, XCells):
row = Y, column = X, (0, 0) = top-left. Requirements for .ctf (the model was
trained on single-phase hexagonal maps): a square grid (JobMode Grid) and one
indexed phase, hexagonal (Laue group 9, 6/mmm); other Laue groups are converted
with a warning.

Usage (from the repo root):
    python restore_your_maps/make_model_input.py restore_your_maps/input_maps/map.ctf
    python restore_your_maps/make_model_input.py restore_your_maps/input_maps/        (every .ctf/.npy/.npz in it)
"""
import argparse
import glob
import os
import re

import numpy as np

EXTS = (".ctf", ".npy", ".npz")


# ----------------------------------------------------------------------
# .ctf
# ----------------------------------------------------------------------
def read_ctf(path):
    """Return (header dict, phase lines, column names, data array, XCells, YCells)."""
    with open(path, errors="replace") as fh:
        lines = fh.read().splitlines()
    hdr, start, cols = {}, None, None
    for i, ln in enumerate(lines):
        p = ln.split("\t")
        if p[0] == "Phase" and len(p) > 2 and p[1] == "X":
            start, cols = i + 1, p
            break
        if len(p) >= 2:
            hdr[p[0]] = p[1]
    if start is None:
        raise ValueError("no 'Phase X Y ...' column line found; is this a .ctf file?")
    n_phases = int(hdr.get("Phases", "1"))
    phase_idx = [i for i, ln in enumerate(lines[:start]) if ln.startswith("Phases\t")]
    phase_lines = lines[phase_idx[0] + 1: phase_idx[0] + 1 + n_phases] if phase_idx else []
    nx, ny = int(hdr["XCells"]), int(hdr["YCells"])
    data = np.loadtxt(lines[start:start + nx * ny], ndmin=2)
    if data.shape[0] != nx * ny:
        raise ValueError(f"{data.shape[0]} data rows, expected XCells x YCells = {nx} x {ny}")
    return hdr, phase_lines, cols, data, nx, ny


def _num(text):
    """Leading number of a header value ('2.5' or a malformed '2.5p' -> 2.5), else NaN."""
    m = re.match(r"\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", text or "")
    return float(m.group(1)) if m else float("nan")


def load_ctf(path):
    hdr, phase_lines, cols, data, nx, ny = read_ctf(path)
    if hdr.get("JobMode", "Grid") != "Grid":
        raise ValueError(f"JobMode {hdr.get('JobMode')}: only square grids are supported")
    c = {k: j for j, k in enumerate(cols)}
    phase = data[:, c["Phase"]].astype(int).reshape(ny, nx)
    euler = np.radians(data[:, [c["Euler1"], c["Euler2"], c["Euler3"]]]).reshape(ny, nx, 3)

    ids = sorted(set(np.unique(phase)) - {0})
    if len(ids) != 1:
        raise ValueError(f"indexed phase ids {ids}: the model handles exactly one indexed phase")
    pid = ids[0]
    pfields = phase_lines[pid - 1].split("\t") if len(phase_lines) >= pid else []
    phase_name = pfields[2] if len(pfields) > 2 else "?"
    laue = pfields[3] if len(pfields) > 3 else "?"
    if laue != "9":
        print(f"  [warn] phase '{phase_name}' has Laue group {laue}; the model was trained "
              f"for hexagonal (Laue group 9, 6/mmm) maps")
    info = {"phase_id": np.int32(pid), "phase_name": phase_name, "laue_group": laue,
            "xstep": np.float32(_num(hdr.get("XStep"))), "ystep": np.float32(_num(hdr.get("YStep")))}
    desc = f"step {_num(hdr.get('XStep'))} um, phase '{phase_name}' (Laue {laue}), "
    return euler, phase == 0, info, desc


# ----------------------------------------------------------------------
# .npy / .npz
# ----------------------------------------------------------------------
def load_array(path, degrees):
    mask = None
    if path.endswith(".npz"):
        with np.load(path) as z:
            key = next((k for k in ("noisy", "euler") if k in z.files), None)
            if key is None:
                raise ValueError(f"no 'noisy' or 'euler' array (has {z.files})")
            euler = np.asarray(z[key], dtype=np.float64)
            if "mask" in z.files:
                mask = np.asarray(z["mask"]).astype(bool)
    else:
        euler = np.load(path).astype(np.float64)

    if euler.ndim != 3 or euler.shape[-1] != 3:
        raise ValueError(f"expected an (H, W, 3) Euler map, got shape {euler.shape}")
    if not np.isfinite(euler).all():
        raise ValueError("NaN or Inf in the Euler map")
    if mask is None:
        mask = np.all(euler == 0, axis=-1)
    elif mask.shape != euler.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} does not match map shape {euler.shape[:2]}")
    if degrees:
        euler = np.radians(euler)
    elif np.abs(euler).max() > 2 * np.pi + 1e-3:
        raise ValueError(f"angles up to {np.abs(euler).max():.1f}: looks like degrees; "
                         f"rerun with --degrees")
    return euler, mask, {}, ""


# ----------------------------------------------------------------------
def convert(path, out_dir, degrees):
    if path.lower().endswith(".ctf"):
        euler, mask, info, desc = load_ctf(path)
    else:
        euler, mask, info, desc = load_array(path, degrees)
    euler = euler.astype(np.float32)
    euler[mask] = 0.0                                    # the model expects 0 at unindexed pixels

    name = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._-]", "_",
                                     os.path.splitext(os.path.basename(path))[0])).strip("_")
    out = os.path.join(out_dir, name + ".npz")
    if os.path.abspath(out) == os.path.abspath(path):
        raise ValueError("output would overwrite the input; use a different --out_dir")
    np.savez_compressed(out, noisy=euler, mask=mask, source=os.path.abspath(path), **info)
    print(f"{os.path.basename(path)} -> {out}\n  {mask.shape[0]} x {mask.shape[1]} px, {desc}"
          f"unindexed {mask.sum()} px ({100 * mask.mean():.2f}%)")


def main():
    ap = argparse.ArgumentParser(description="Turn .ctf / .npy / .npz EBSD maps into model input (.npz).")
    ap.add_argument("inputs", nargs="+", help=".ctf/.npy/.npz files and/or folders (searched recursively)")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_input"),
                    help="output folder (default: restore_your_maps/model_input)")
    ap.add_argument("--degrees", action="store_true",
                    help=".npy/.npz angles are in degrees (.ctf is always read as degrees)")
    a = ap.parse_args()

    files = []
    for p in a.inputs:
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, "**", "*"), recursive=True)
                            if f.lower().endswith(EXTS) and not f.endswith("_restored.npz"))
        else:
            files.append(p)
    if not files:
        raise SystemExit("no .ctf, .npy or .npz files found")
    os.makedirs(a.out_dir, exist_ok=True)
    n_err = 0
    for f in files:
        try:
            if not f.lower().endswith(EXTS):
                raise ValueError(f"unsupported file type (use {', '.join(EXTS)})")
            convert(f, a.out_dir, a.degrees)
        except Exception as e:                                   # keep going
            n_err += 1
            print(f"[error] {f}: {e}")
    if n_err:
        raise SystemExit(f"{n_err} of {len(files)} file(s) failed")


if __name__ == "__main__":
    main()
