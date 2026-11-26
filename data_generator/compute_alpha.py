#!/usr/bin/env python3
"""
Precompute tau and alpha edge weights (loss Term 2) for every noisy patch.

Steps per patch:
    Euler map -> rotation matrices -> symmetry-reduced neighbor distances d
    d_v   : valley between within-grain and boundary distances
    d_c   : 99th percentile of {d < d_v}
    tau   : d_c / ln(1/eta)
    alpha : exp(-d / tau)

Saves tau, d_c, d_v, eta, alpha_right (P, P-1), alpha_down (P-1, P).

Run:
    python data_generator/compute_alpha.py \
        --patches_root data_generator/data/patches/training \
        --eta 0.1
"""
import os
# Prevent every multiprocessing worker from spawning extra BLAS threads.
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
import time
import argparse
from pathlib import Path
from functools import partial
from multiprocessing import Pool
import numpy as np
from scipy.stats import gaussian_kde
from scipy.signal import argrelextrema
# Make repository root importable.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from basic_scripts.symmetry_operators import hexops, cubicops
from basic_scripts.euler_conversion import euler_to_6d, sixd_to_matrix
from basic_scripts.orientation_distance import frobenius_distance

def neighbour_distances(R, sym_ops):
    """Right/down symmetry-reduced neighbour distances for a (P,P,3,3) patch.
    d_right (P,P-1) = dist(R[:, :-1], R[:, 1:]);  d_down (P-1,P) = dist(R[:-1], R[1:]).
    Matches losses.term2_regularization's slicing/convention."""
    d_right = frobenius_distance(R[:, :-1], R[:, 1:], sym_ops)
    d_down = frobenius_distance(R[:-1, :], R[1:, :], sym_ops)
    return d_right, d_down
# ---------------------------------------------------------------------------
# Method B
# ---------------------------------------------------------------------------
def find_dv(d, grid=1000, order=15, lo=0.10, hi_frac=0.95,
            right_ratio=1.3):
    """Find the deepest interior valley separating intra-grain and boundary distances."""
    d = np.asarray(d, dtype=np.float64).ravel()
    if d.size == 0:
        return 0.0
    if d.size < 8 or d.max() <= d.min():
        return float(d.max())
    xs = np.linspace(d.min(), d.max(), grid)
    ys = gaussian_kde(d)(xs)
    mins = argrelextrema(ys, np.less, order=order)[0]
    maxs = argrelextrema(ys, np.greater, order=order)[0]
    hi = hi_frac * d.max()
    candidates = [m for m in mins if lo < xs[m] < hi]
    if not candidates:
        return float(xs[np.argmin(ys)])
    def has_right_hump(m):
        return any(
            xs[mx] > xs[m] and ys[mx] > right_ratio * ys[m]
            for mx in maxs
        )
    good = [m for m in candidates if has_right_hump(m)]
    candidates = good if good else candidates
    return float(xs[min(candidates, key=lambda m: ys[m])])
def method_b_tau(distances, eta, quantile=99.0, tau_min=1e-12):
    """Compute Method-B tau, d_c, and d_v."""
    distances = np.asarray(distances, dtype=np.float64).ravel()
    if distances.size == 0:
        return float(tau_min), 0.0, 0.0
    d_v = find_dv(distances)
    intra = distances[distances < d_v]
    if intra.size == 0:
        intra = distances
    d_c = float(np.percentile(intra, quantile))
    tau = max(d_c / np.log(1.0 / eta), tau_min)
    return float(tau), d_c, float(d_v)
# ---------------------------------------------------------------------------
# Process one patch
# ---------------------------------------------------------------------------
def _sidecar_path(path, cfg):
    rel = Path(path).resolve().relative_to(cfg["patches_root"])
    return cfg["out_root"] / rel
def _process_patch(path, cfg):
    try:
        sidecar = None
        # Separate-output mode.
        if cfg["out_root"] is not None:
            sidecar = _sidecar_path(path, cfg)
            if sidecar.exists() and not cfg["overwrite"]:
                return True, ("skip", path)
        # Load patch.
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            # In-place mode.
            if (
                cfg["out_root"] is None
                and "d_c" in files
                and not cfg["overwrite"]
            ):
                return True, ("skip", path)
            if "noisy" not in files:
                return False, f"{path}: no 'noisy' array"
            noisy = data["noisy"].astype(np.float32)
            mask = data["mask"] if "mask" in files else None
            if cfg["out_root"] is None:
                store = {k: data[k] for k in files}
        if noisy.ndim != 3 or noisy.shape[-1] != 3:
            return False, f"{path}: bad noisy shape {noisy.shape}"
        # Euler -> 6D -> rotation matrices.
        R = sixd_to_matrix(euler_to_6d(noisy))
        # Symmetry-aware right/down neighbour distances.
        d_right, d_down = neighbour_distances(R, cfg["sym_ops"])
        # Distances used to calibrate tau.
        if cfg["exclude_missing"] and mask is not None:
            missing = mask.astype(bool)
            valid_right = ~(missing[:, :-1] | missing[:, 1:])
            valid_down = ~(missing[:-1, :] | missing[1:, :])
            distances = np.concatenate([
                d_right[valid_right],
                d_down[valid_down],
            ])
        else:
            distances = np.concatenate([
                d_right.ravel(),
                d_down.ravel(),
            ])
        tau, d_c, d_v = method_b_tau(
            distances,
            cfg["eta"],
            cfg["quantile"],
            cfg["tau_min"],
        )
        result = {
            "tau": np.float32(tau),
            "d_c": np.float32(d_c),
            "d_v": np.float32(d_v),
            "eta": np.float32(cfg["eta"]),
            "alpha_right": np.exp(-d_right / tau).astype(np.float32),
            "alpha_down": np.exp(-d_down / tau).astype(np.float32),
        }
        # Save.
        if cfg["out_root"] is None:
            store.update(result)
            tmp = path + ".tmp.npz"
            np.savez(tmp, **store)
            os.replace(tmp, path)
        else:
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            tmp = str(sidecar) + ".tmp.npz"
            np.savez(tmp, **result)
            os.replace(tmp, sidecar)
        return True, ("done", path)
    except Exception as e:
        return False, f"ERROR {path}: {e}"
# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def compute_alpha(
    patches_root,
    out_root=None,
    eta=0.1,
    symmetry="hex",
    quantile=99.0,
    exclude_missing=False,
    tau_min=1e-12,
    overwrite=False,
    workers=None,
    verbose=True,
):
    """Precompute Method-B tau and alpha weights for all patch .npz files."""
    root = Path(patches_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"patches root not found: {root}")
    paths = sorted(str(p) for p in root.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz patches under {root}")
    if not 0.0 < eta < 1.0:
        raise ValueError(f"eta must be in (0, 1), got {eta}")
    if not 0.0 <= quantile <= 100.0:
        raise ValueError(f"quantile must be in [0, 100], got {quantile}")
    out = Path(out_root).resolve() if out_root else None
    sym_ops = hexops() if symmetry == "hex" else cubicops()
    sym_ops = sym_ops.astype(np.float64)
    cfg = {
        "eta": float(eta),
        "sym_ops": sym_ops,
        "quantile": float(quantile),
        "exclude_missing": bool(exclude_missing),
        "tau_min": float(tau_min),
        "overwrite": bool(overwrite),
        "patches_root": root,
        "out_root": out,
    }
    if workers is None:
        workers = os.environ.get("SLURM_CPUS_PER_TASK")
        if workers is not None:
            workers = int(workers)
        else:
            try:
                workers = len(os.sched_getaffinity(0))
            except AttributeError:
                workers = os.cpu_count() or 1
    workers = max(1, min(int(workers), len(paths)))
    if verbose:
        print(f"patches root : {root}")
        print(f"output       : {out if out else 'IN PLACE'}")
        print(f"patches      : {len(paths)}")
        print(f"symmetry     : {symmetry}")
        print(f"Method B     : Q{quantile:g}(D_intra)")
        print(f"eta          : {eta}")
        print(f"tau_min      : {tau_min}")
        print(f"workers      : {workers}\n")
    start = time.time()
    done = 0
    skipped = 0
    errors = 0
    worker = partial(_process_patch, cfg=cfg)
    with Pool(workers) as pool:
        for ok, info in pool.imap_unordered(worker, paths, chunksize=16):
            if not ok:
                errors += 1
                if verbose:
                    print(info)
            elif info[0] == "skip":
                skipped += 1
            else:
                done += 1
            total = done + skipped + errors
            if verbose and (total % 1000 == 0 or total == len(paths)):
                elapsed = time.time() - start
                remaining = elapsed / total * (len(paths) - total)
                print(
                    f"[{total}/{len(paths)}] "
                    f"done={done} skip={skipped} err={errors} "
                    f"elapsed={elapsed / 60:.1f} min "
                    f"ETA={remaining / 60:.1f} min"
                )
    if verbose:
        elapsed = (time.time() - start) / 60
        print(
            f"\nFinished: {done} written, "
            f"{skipped} skipped, {errors} errors "
            f"in {elapsed:.1f} min"
        )
    return {
        "written": done,
        "skipped": skipped,
        "errors": errors,
        "total": len(paths),
    }
# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cli():
    p = argparse.ArgumentParser(description="Precompute Method-B tau and alpha weights.")
    p.add_argument("--patches_root", required=True)
    p.add_argument("--out_root", default=None)
    p.add_argument("--eta", type=float, default=0.1)
    p.add_argument("--symmetry", choices=["hex", "cubic"], default="hex")
    p.add_argument("--quantile", type=float, default=99.0)
    p.add_argument("--exclude_missing_edges", action="store_true")
    p.add_argument("--tau_min", type=float, default=1e-12)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    compute_alpha(
        args.patches_root,
        out_root=args.out_root,
        eta=args.eta,
        symmetry=args.symmetry,
        quantile=args.quantile,
        exclude_missing=args.exclude_missing_edges,
        tau_min=args.tau_min,
        overwrite=args.overwrite,
        workers=args.workers,
    )
if __name__ == "__main__":
    _cli()
