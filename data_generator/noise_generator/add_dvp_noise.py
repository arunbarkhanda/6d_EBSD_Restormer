#!/usr/bin/env python3
"""
Add DVP (de la Vallee Poussin) orientation noise to clean EBSD maps.

Each clean map is corrupted at one or more halfwidths (in degrees) and saved to
a per-halfwidth folder, keeping the input's subfolder structure:

    clean_dir/sub/map.npy  ->  out_dir/dvp12/sub/map.npy

Runs in parallel. Each (map, halfwidth) uses its own seed derived from --seed,
so the output is identical for a given --seed regardless of the number of workers.
Angles stay in radians.

Only DVP noise is added here; misindexing and missing data are added later by
data_generator/preprocess_data.py.

Example (from the repo root):
    python data_generator/noise_generator/add_dvp_noise.py \
        --clean_dir data_generator/data/clean_data/training \
        --out_dir   data_generator/data/dvp_data/training \
        --halfwidths 2 4 8 12 --seed 42 --workers 8
"""

import os

# Keep each worker single-threaded so N workers don't each spawn N BLAS
# threads (oversubscription). Must be set BEFORE numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glob
import time
import hashlib
import argparse
from multiprocessing import Pool

import numpy as np

from dvp_noise import add_dvp_noise


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hw_folder(hw):
    """Subfolder name for a halfwidth, e.g. 8 -> 'dvp08', 12 -> 'dvp12'."""
    return f"dvp{int(round(hw)):02d}"


def _seed_for(base_seed, hw, rel):
    """Deterministic, order- and worker-count-independent seed for one
    (map, halfwidth). Keyed on the map's relative path so it is stable under
    reordering and safe across parallel workers."""
    key = f"{int(base_seed)}|{int(round(hw))}|{rel}".encode("utf-8")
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


# ---------------------------------------------------------------------------
# Worker: one clean map, all halfwidths
# ---------------------------------------------------------------------------

def _process_map(task):
    """Add DVP noise at every halfwidth for a single clean map.

    task = (clean_path, clean_dir, out_dir, halfwidths, base_seed)
    Loads the clean map once; each halfwidth is seeded independently.
    """
    clean_path, clean_dir, out_dir, halfwidths, base_seed = task
    try:
        clean = np.load(clean_path).astype(np.float32)
        rel = os.path.relpath(clean_path, clean_dir)   # e.g. "32001_34000/32001.npy"

        for hw in halfwidths:
            out_path = os.path.join(out_dir, _hw_folder(hw), rel)
            # Resumable: skip work already on disk.
            if os.path.exists(out_path):
                continue
            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            rng = np.random.default_rng(_seed_for(base_seed, hw, rel))

            if hw == 0:
                noisy = clean.copy()                              # dvp00: no noise
            else:
                noisy = add_dvp_noise(clean, rng, halfwidth_deg=hw)   # radians, no normalisation
            np.save(out_path, noisy)
 
        return True, clean_path
    except Exception as e:                              # noqa: BLE001
        return False, f"ERROR {clean_path}: {e}"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def generate_dvp_dataset(clean_dir, out_dir, halfwidths,
                         seed=42, file_type="*.npy", workers=None):
    """Apply DVP noise at each halfwidth in parallel, mirroring the input tree."""

    pattern = os.path.join(clean_dir, "**", file_type)
    clean_paths = sorted(glob.glob(pattern, recursive=True))
    if not clean_paths:
        raise FileNotFoundError(
            f"no clean maps matching {file_type} under {clean_dir} (searched recursively)")

    workers = int(workers) if workers else _default_workers()
    workers = max(1, min(workers, len(clean_paths)))

    print(f"clean maps      : {len(clean_paths)}")
    print(f"halfwidths      : {list(halfwidths)}")
    print(f"seed            : {seed}  (per-map deterministic; worker-count independent)")
    print(f"workers         : {workers}")
    print(f"output root     : {out_dir}")
    print(f"structure       : mirroring input subfolders under each dvpXX/\n")

    tasks = [(p, clean_dir, out_dir, list(halfwidths), int(seed)) for p in clean_paths]

    t0 = time.time()
    done = errors = 0
    n = len(tasks)
    with Pool(workers) as pool:
        for ok, info in pool.imap_unordered(_process_map, tasks, chunksize=8):
            done += 1
            if not ok:
                errors += 1
                print(info)
            if done % 1000 == 0 or done == n:
                elapsed = time.time() - t0
                eta = (elapsed / done) * (n - done)
                print(f"  [{done}/{n}] elapsed {elapsed/60:.1f} min  "
                      f"ETA {eta/60:.1f} min  errors {errors}")

    total = len(clean_paths) * len(halfwidths)
    print(f"\ndone. {done} maps processed ({total} target outputs) "
          f"under {out_dir}  |  errors: {errors}  |  "
          f"{(time.time()-t0)/60:.1f} min")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    p = argparse.ArgumentParser(
        description="Parallel, reproducible DVP-noise generator for EBSD maps "
                    "(recursive, structure-preserving, radians).")
    p.add_argument("--clean_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--halfwidths", type=float, nargs="+", required=True,
                   help="e.g. --halfwidths 2 4 8 12")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=None,
                   help="CPU workers (default: SLURM_CPUS_PER_TASK or core count)")
    p.add_argument("--file_type", default="*.npy")
    args = p.parse_args()

    generate_dvp_dataset(args.clean_dir, args.out_dir, args.halfwidths,
                         seed=args.seed, file_type=args.file_type,
                         workers=args.workers)


if __name__ == "__main__":
    _cli()
