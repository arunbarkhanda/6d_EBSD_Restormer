#!/usr/bin/env python3
"""
Build (clean, noisy, mask) training patches from DVP-noisy EBSD maps.

For each DVP-noisy map and its matching clean map, random patches are cropped
from the same locations. Each patch is then corrupted independently with
randomly sampled levels of misorientation and missing data (grain-boundary,
random, square and strip dropouts).

Each patch is saved as <map>_p<j>.npz with clean (P, P, 3), noisy (P, P, 3),
mask (P, P; 1 = missing) and the corruption levels used. Subfolders are kept:

    dvp_root/dvp12/sub/map.npy  ->  out_dir/dvp12/sub/map_p0.npz

Runs in parallel. Each map's seed is derived from --seed, the dvp folder and the
map path, so the output does not depend on worker count or order.
"""

import os

# Keep each worker single-threaded so N workers don't each spawn N BLAS
# threads (oversubscription). Must be set BEFORE numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import glob
import time
import hashlib
import argparse
from pathlib import Path
from functools import partial
from multiprocessing import Pool

import numpy as np

# The noise generators live in data/noise_generator/, not next to this file.
_NOISE_DIR = Path(__file__).resolve().parent / "noise_generator"
if str(_NOISE_DIR) not in sys.path:
    sys.path.insert(0, str(_NOISE_DIR))

from random_misorientation_noise import add_random_misorientation
from missing_data_noise import add_missing_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hw_folder(hw):
    """Subfolder name for a halfwidth, e.g. 8 -> 'dvp08', 12 -> 'dvp12'."""
    return f"dvp{int(round(hw)):02d}"


def _seed_for(base_seed, hw_name, rel):
    """Deterministic, order- and worker-count-independent seed for one map,
    keyed on the dvp folder name and the map's relative path."""
    key = f"{int(base_seed)}|{hw_name}|{rel}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little")


def _default_workers():
    """Match the SLURM allocation when present, else the affinity mask."""
    v = os.environ.get("SLURM_CPUS_PER_TASK")
    if v:
        return int(v)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _random_crops(shape_hw, patch_size, num_patches, rng):
    """Random (row, col) top-left corners for num_patches patches."""
    H, W = shape_hw
    if H < patch_size or W < patch_size:
        raise ValueError(
            f"map {H}x{W} is smaller than patch {patch_size}x{patch_size}")
    rows = rng.integers(0, H - patch_size + 1, size=num_patches)
    cols = rng.integers(0, W - patch_size + 1, size=num_patches)
    return list(zip(rows.tolist(), cols.tolist()))


def _check_range(name, rng_pair, is_int=False):
    """Validate a [min, max] range: min <= max and both >= 0."""
    lo, hi = rng_pair
    if lo < 0 or hi < 0 or lo > hi:
        raise ValueError(f"{name} must be a [min, max] with 0 <= min <= max, got {rng_pair}")
    return (int(lo), int(hi)) if is_int else (float(lo), float(hi))


def _sample_fraction(rng, frac_range):
    """Uniform random fraction in [min, max]."""
    lo, hi = frac_range
    return float(rng.uniform(lo, hi))


def _sample_count(rng, count_range):
    """Random integer count in [min, max] (both inclusive)."""
    lo, hi = count_range
    return int(rng.integers(int(lo), int(hi) + 1))


# ---------------------------------------------------------------------------
# Worker: one DVP-noisy map -> its num_patches patch pairs
# ---------------------------------------------------------------------------

def _process_map(task, cfg):
    """Build all patches for a single DVP-noisy map.

    task = (dvp_path, sub, hw_name, rel)
    cfg  = dict of the static parameters shared by every task.
    """
    dvp_path, sub, hw_name, rel = task
    try:
        clean_path = os.path.join(cfg["clean_dir"], rel)
        if not os.path.exists(clean_path):
            return False, f"no clean target for {dvp_path} (expected {clean_path})"

        stem = os.path.splitext(os.path.basename(dvp_path))[0]
        rel_dir = os.path.dirname(rel)
        patch_out_dir = (os.path.join(cfg["out_dir"], hw_name, rel_dir)
                         if rel_dir else os.path.join(cfg["out_dir"], hw_name))

        # Resumable: if the last patch for this map exists, assume it's done.
        last_patch = os.path.join(patch_out_dir, f"{stem}_p{cfg['num_patches'] - 1}.npz")
        if os.path.exists(last_patch):
            return True, dvp_path

        noisy = np.load(dvp_path).astype(np.float32)   # DVP-noisy full map
        clean = np.load(clean_path).astype(np.float32)
        if noisy.shape != clean.shape:
            return False, (f"shape mismatch: {dvp_path} {noisy.shape} vs "
                           f"{clean_path} {clean.shape}")

        os.makedirs(patch_out_dir, exist_ok=True)

        # deterministic per-map RNG (identity = seed, dvp folder, rel path)
        rng = np.random.default_rng(_seed_for(cfg["seed"], hw_name, rel))

        for j, (r, c) in enumerate(
                _random_crops(noisy.shape[:2], cfg["patch_size"], cfg["num_patches"], rng)):
            rs, cs = slice(r, r + cfg["patch_size"]), slice(c, c + cfg["patch_size"])
            clean_p = clean[rs, cs, :].astype(np.float32)
            noisy_p = noisy[rs, cs, :].astype(np.float32)   # DVP already baked in

            # per-patch random corruption levels (0 is possible -> near-clean)
            mis_f = _sample_fraction(rng, cfg["mis_frac_range"])
            uni_f = _sample_fraction(rng, cfg["unindexed_frac_range"])
            bnd_f = _sample_fraction(rng, cfg["boundary_frac_range"])
            n_sq = _sample_count(rng, cfg["num_squares_range"])
            n_st = _sample_count(rng, cfg["num_strips_range"])

            # (a) misorientation, then (b-d) missing data -- on THIS patch
            corr = add_random_misorientation(noisy_p, rng, fraction=mis_f)
            corr, mask_p = add_missing_data(
                corr, rng,
                unindexed_frac=uni_f,
                boundary_frac=bnd_f, boundary_angle_deg=cfg["boundary_angle_deg"],
                num_squares=n_sq, square_width=cfg["square_width"],
                num_strips=n_st, strip_width=cfg["strip_width"],
                strip_orientation=cfg["strip_orientation"],
            )

            np.savez(
                os.path.join(patch_out_dir, f"{stem}_p{j}.npz"),
                clean=clean_p, noisy=corr.astype(np.float32), mask=mask_p,
                # sampled severities (metadata; ignored by the dataset loader)
                mis_frac=np.float32(mis_f),
                unindexed_frac=np.float32(uni_f),
                boundary_frac=np.float32(bnd_f),
                num_squares=np.int32(n_sq),
                num_strips=np.int32(n_st),
            )

        return True, dvp_path
    except Exception as e:                              # noqa: BLE001
        return False, f"ERROR {dvp_path}: {e}"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def preprocess(dvp_root, clean_dir, out_dir, halfwidths=None,
               num_patches=4, patch_size=128, seed=42,
               mis_frac_range=(0.0, 0.20),
               unindexed_frac_range=(0.0, 0.20),
               boundary_frac_range=(0.0, 0.20), boundary_angle_deg=5.0,
               num_squares_range=(0, 20), square_width=15,
               num_strips_range=(0, 0), strip_width=5, strip_orientation="random",
               file_type="*.npy", workers=None):
    """Cut patches and corrupt each one with a randomly-sampled severity, in
    parallel. Nested dvpXX/<subfolder>/ layouts are supported; noisy maps are
    found recursively, clean targets matched by relative path, and the output
    patch tree mirrors the input subfolder structure."""

    cfg = {
        "clean_dir": clean_dir,
        "out_dir": out_dir,
        "num_patches": int(num_patches),
        "patch_size": int(patch_size),
        "seed": int(seed),
        "mis_frac_range": _check_range("mis_frac_range", mis_frac_range),
        "unindexed_frac_range": _check_range("unindexed_frac_range", unindexed_frac_range),
        "boundary_frac_range": _check_range("boundary_frac_range", boundary_frac_range),
        "boundary_angle_deg": boundary_angle_deg,
        "num_squares_range": _check_range("num_squares_range", num_squares_range, is_int=True),
        "square_width": square_width,
        "num_strips_range": _check_range("num_strips_range", num_strips_range, is_int=True),
        "strip_width": strip_width,
        "strip_orientation": strip_orientation,
    }

    if halfwidths is None:
        subs = sorted(glob.glob(os.path.join(dvp_root, "dvp*")))
    else:
        subs = [os.path.join(dvp_root, _hw_folder(hw)) for hw in halfwidths]
    if not subs:
        raise FileNotFoundError(f"no dvpXX subfolders found under {dvp_root}")

    # Build the full task list across all dvpXX/ folders (recursive).
    tasks = []
    for sub in subs:
        if not os.path.isdir(sub):
            raise FileNotFoundError(f"dvp subfolder not found: {sub}")
        hw_name = os.path.basename(sub)
        noisy_paths = sorted(glob.glob(os.path.join(sub, "**", file_type), recursive=True))
        for dvp_path in noisy_paths:
            rel = os.path.relpath(dvp_path, sub)     # e.g. "32001_34000/32001.npy"
            tasks.append((dvp_path, sub, hw_name, rel))

    if not tasks:
        raise FileNotFoundError(f"no noisy maps matching {file_type} under {dvp_root}")

    workers = int(workers) if workers else _default_workers()
    workers = max(1, min(workers, len(tasks)))

    print(f"dvp subfolders  : {[os.path.basename(s) for s in subs]}")
    print(f"noisy maps      : {len(tasks)}")
    print(f"patches/map     : {num_patches}   patch size: {patch_size}")
    print(f"misindex range  : {cfg['mis_frac_range']}   unindexed range: {cfg['unindexed_frac_range']}")
    print(f"boundary range  : {cfg['boundary_frac_range']}   squares range: {cfg['num_squares_range']}")
    print(f"seed            : {seed}  (per-map deterministic; worker-count independent)")
    print(f"workers         : {workers}")
    print(f"output root     : {out_dir}")
    print(f"structure       : recursive; mirroring input subfolders under each dvpXX/\n")

    t0 = time.time()
    done = errors = 0
    n = len(tasks)
    worker = partial(_process_map, cfg=cfg)
    with Pool(workers) as pool:
        for ok, info in pool.imap_unordered(worker, tasks, chunksize=8):
            done += 1
            if not ok:
                errors += 1
                print(info)
            if done % 1000 == 0 or done == n:
                elapsed = time.time() - t0
                eta = (elapsed / done) * (n - done)
                print(f"  [{done}/{n}] elapsed {elapsed/60:.1f} min  "
                      f"ETA {eta/60:.1f} min  errors {errors}")

    print(f"\ndone. {done} maps -> {done * num_patches} patch pairs "
          f"under {out_dir}  |  errors: {errors}  |  "
          f"{(time.time()-t0)/60:.1f} min")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    p = argparse.ArgumentParser(
        description="Build (clean, noisy, mask) training patches with random per-patch severity "
                    "(parallel, reproducible, recursive, structure-preserving).")
    p.add_argument("--dvp_root", required=True)
    p.add_argument("--clean_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--halfwidths", type=float, nargs="+", default=None)
    p.add_argument("--num_patches", type=int, default=4)
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=None,
                   help="CPU workers (default: SLURM_CPUS_PER_TASK or core count)")

    # corruption ranges: each patch draws a random level in [MIN, MAX]
    p.add_argument("--mis_frac_range", type=float, nargs=2, default=[0.0, 0.20], metavar=("MIN", "MAX"))
    p.add_argument("--unindexed_frac_range", type=float, nargs=2, default=[0.0, 0.20], metavar=("MIN", "MAX"))
    p.add_argument("--boundary_frac_range", type=float, nargs=2, default=[0.0, 0.20], metavar=("MIN", "MAX"))
    p.add_argument("--boundary_angle_deg", type=float, default=5.0)
    p.add_argument("--num_squares_range", type=int, nargs=2, default=[0, 20], metavar=("MIN", "MAX"))
    p.add_argument("--square_width", type=int, default=15)
    p.add_argument("--num_strips_range", type=int, nargs=2, default=[0, 0], metavar=("MIN", "MAX"))
    p.add_argument("--strip_width", type=int, default=5)
    p.add_argument("--strip_orientation", default="random",
                   choices=["horizontal", "vertical", "diagonal", "random"])

    p.add_argument("--file_type", default="*.npy")
    args = p.parse_args()

    preprocess(
        args.dvp_root, args.clean_dir, args.out_dir,
        halfwidths=args.halfwidths,
        num_patches=args.num_patches, patch_size=args.patch_size, seed=args.seed,
        mis_frac_range=tuple(args.mis_frac_range),
        unindexed_frac_range=tuple(args.unindexed_frac_range),
        boundary_frac_range=tuple(args.boundary_frac_range),
        boundary_angle_deg=args.boundary_angle_deg,
        num_squares_range=tuple(args.num_squares_range), square_width=args.square_width,
        num_strips_range=tuple(args.num_strips_range), strip_width=args.strip_width,
        strip_orientation=args.strip_orientation,
        file_type=args.file_type, workers=args.workers,
    )


if __name__ == "__main__":
    _cli()
