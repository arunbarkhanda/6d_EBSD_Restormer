#!/usr/bin/env python3
"""
Evaluate a trained checkpoint on the test set.

Prints and saves (JSON) summary metrics per noise level (dvp00, dvp02, ...) and
overall. No restored maps are saved. Run from the repo root.

Inference: overlapping 128x128 tiles (default overlap 64 px), blended with
symmetry-aware alignment, fp32.

Metrics (degrees, symmetry-reduced disorientation to the clean map), over all,
observed and missing pixels, for the restored map and the noisy input:
    deg_*  mean per map, then mean +/- std over maps (each map weighted equally)
    E_*    pooled over all pixels of all maps (each pixel weighted equally)
E_all equals deg_all for equal-size maps; E_miss gives more weight to maps
with more missing pixels.

Input modes:
    default         <test_root>/dvpXX/**/*.npz with clean, noisy, mask
                    (from data_generator/preprocess_test_data.py)
    --clean_root    DVP-only .npy maps; the clean map is found at the same
                    relative path under --clean_root. No missing pixels, so
                    the *_miss metrics are reported as n/a.

Examples:
    python eval_test.py --test_root data_generator/data/patches/test \
        --ckpt runs/final/best.pt
    python eval_test.py --test_root data_generator/data/dvp_data/testing \
        --clean_root data_generator/data/clean_data/testing --ckpt runs/final/best.pt
"""

import argparse, json, os, sys, time
from collections import defaultdict
import numpy as np


# ----------------------------------------------------------------------
# checkpoint / model
# ----------------------------------------------------------------------
def strip_prefixes(state):
    """Drop torch.compile ('_orig_mod.') / DDP ('module.') prefixes."""
    out = {}
    for k, v in state.items():
        changed = True
        while changed:
            changed = False
            for p in ("_orig_mod.", "module."):
                if k.startswith(p):
                    k, changed = k[len(p):], True
        out[k] = v
    return out


def extract_state_dict(ck):
    if isinstance(ck, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in ck and isinstance(ck[key], dict):
                return ck[key]
    return ck


def build_model(state, Restormer, device):
    dim = next(int(v.shape[0]) for k, v in state.items() if k.endswith("patch_embed.proj.weight"))
    model = Restormer(inp_channels=7, out_channels=6, dim=dim,
                      num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                      heads=[1, 2, 4, 8], ffn_expansion_factor=2.66).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[info] model dim={dim}")
    return model


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
def load_map(path):
    with np.load(path) as d:
        for k in ("noisy", "mask", "clean"):
            if k not in d.files:
                raise ValueError(f"missing array '{k}' (has {d.files})")
        noisy = np.asarray(d["noisy"], dtype=np.float32)
        mask = np.asarray(d["mask"]).astype(bool)
        clean = np.asarray(d["clean"], dtype=np.float32)
    if noisy.ndim != 3 or noisy.shape[-1] != 3 or clean.shape != noisy.shape \
            or mask.shape != noisy.shape[:2]:
        raise ValueError(f"bad shapes noisy{noisy.shape} clean{clean.shape} mask{mask.shape}")
    if not (np.isfinite(noisy).all() and np.isfinite(clean).all()):
        raise ValueError("NaN/Inf in noisy or clean")
    return noisy, mask, clean


def load_pair(noisy_path, clean_path):
    """.npy pair mode: noisy + clean Euler maps; mask = all-zero noisy pixels."""
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(f"no clean map at {clean_path}")
    noisy = np.load(noisy_path).astype(np.float32)
    clean = np.load(clean_path).astype(np.float32)
    if noisy.ndim != 3 or noisy.shape[-1] != 3 or clean.shape != noisy.shape:
        raise ValueError(f"bad shapes noisy{noisy.shape} clean{clean.shape}")
    if not (np.isfinite(noisy).all() and np.isfinite(clean).all()):
        raise ValueError("NaN/Inf in noisy or clean")
    mask = np.all(noisy == 0, axis=-1)
    return noisy, mask, clean


def collect(test_root, ext=".npz"):
    """{group: [paths]}; group = first folder under test_root (e.g. dvp04).
    Follows symlinked folders."""
    groups = defaultdict(list)
    for dirpath, _, files in os.walk(test_root, followlinks=True):
        rel = os.path.relpath(dirpath, test_root)
        g = rel.split(os.sep)[0] if rel != "." else "root"
        groups[g] += [os.path.join(dirpath, f) for f in files
                      if f.endswith(ext) and not f.endswith("_restored" + ext)]
    return {g: sorted(p) for g, p in sorted(groups.items()) if p}


# ----------------------------------------------------------------------
# tiled inference with symmetry-aware blending
# ----------------------------------------------------------------------
def align_sym(pred, ref, sym_ops, sixd_to_matrix, torch):
    """Per pixel, replace pred (1,6,h,w) by the symmetry-equivalent S@R that is
    closest to ref (1,6,h,w). Returns orthonormal 6D (first two columns of R)."""
    Rp = sixd_to_matrix(pred[0].permute(1, 2, 0))                     # (h,w,3,3)
    Rr = sixd_to_matrix(ref[0].permute(1, 2, 0))
    RpS = torch.einsum("sij,hwjk->hwsik", sym_ops, Rp)                # (h,w,S,3,3)
    best = (Rr.unsqueeze(2) * RpS).sum(dim=(-2, -1)).argmax(dim=-1)   # (h,w)
    R = torch.gather(RpS, 2, best[..., None, None, None].expand(-1, -1, 1, 3, 3))[:, :, 0]
    return torch.cat([R[..., 0], R[..., 1]], dim=-1).permute(2, 0, 1)[None]


def forward_tiled(model, inp7, torch, sym_ops, sixd_to_matrix, tile=128, overlap=64):
    """Slide tile x tile windows (stride tile-overlap) and blend with a linear
    taper. Symmetry-aware: before accumulating, each tile's prediction is
    rotated per pixel to the crystal-symmetry equivalent closest to what is
    already blended there, so overlapping predictions average correctly."""
    _, _, H, W = inp7.shape
    dev = inp7.device
    out = torch.zeros((1, 6, H, W), device=dev)
    wsum = torch.zeros((1, 1, H, W), device=dev)

    w1 = torch.ones(tile, device=dev)
    if overlap > 0:
        ramp = torch.linspace(0, 1, overlap + 2, device=dev)[1:-1]
        w1[:overlap] = ramp
        w1[tile - overlap:] = ramp.flip(0)
    win = (w1[:, None] * w1[None, :])[None, None]
    stride = tile - overlap

    def starts(n):
        if n <= tile:
            return [0]
        s = list(range(0, n - tile + 1, stride))
        if s[-1] != n - tile:
            s.append(n - tile)
        return s

    for y in starts(H):
        for x in starts(W):
            patch = inp7[:, :, y:y + tile, x:x + tile]
            ph, pw = tile - patch.shape[2], tile - patch.shape[3]
            if ph or pw:                                   # map smaller than tile
                patch = torch.nn.functional.pad(patch, (0, pw, 0, ph), mode="reflect")
            with torch.no_grad():
                pred = model(patch)
            pred = pred[:, :, :tile - ph, :tile - pw]
            h, w = pred.shape[2:]
            ws = wsum[:, :, y:y + h, x:x + w]
            ref = torch.where(ws > 0, out[:, :, y:y + h, x:x + w] / ws.clamp_min(1e-8), pred)
            pred = align_sym(pred, ref, sym_ops, sixd_to_matrix, torch)
            out[:, :, y:y + h, x:x + w] += pred * win[:, :, :h, :w]
            wsum[:, :, y:y + h, x:x + w] += win[:, :, :h, :w]
    return out / wsum.clamp_min(1e-8)


# ----------------------------------------------------------------------
def stats(v):
    v = np.asarray([x for x in v if x is not None], dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--clean_root", default=None,
                    help=".npy pair mode: folder of clean maps (same relative paths as "
                         "inside each <test_root>/dvpXX/)")
    ap.add_argument("--repo", default=os.getcwd(),
                    help="repo root containing ebsd_restormer/ and basic_scripts/ (default: cwd)")
    ap.add_argument("--out", default=None, help="summary JSON (default: <ckpt dir>/test_summary.json)")
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--symmetry", choices=["hex", "cubic"], default="hex")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    import torch
    from ebsd_restormer.restormer_arch import Restormer
    from ebsd_restormer.loss_utility import (mean_disorientation_deg, HEX_SYM_OPS,
                                             CUBIC_SYM_OPS, sixd_to_matrix)
    from basic_scripts.euler_conversion import euler_to_6d

    dev = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu")
    sym = (CUBIC_SYM_OPS if a.symmetry == "cubic" else HEX_SYM_OPS).to(dev)

    try:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(a.ckpt, map_location="cpu")
    model = build_model(strip_prefixes(extract_state_dict(ck)), Restormer, dev)

    npy_mode = a.clean_root is not None
    groups = collect(a.test_root, ".npy" if npy_mode else ".npz")
    if not groups:
        raise SystemExit(f"no {'.npy' if npy_mode else '.npz'} found under {a.test_root}")
    total = sum(len(v) for v in groups.values())
    print(f"[info] device={dev}  tile={a.tile} overlap={a.overlap}  fp32  no TTA  maps={total}"
          f"  mode={'npy pairs (clean from ' + a.clean_root + ')' if npy_mode else 'npz'}")
    for g, p in groups.items():
        print(f"         {g}: {len(p)}")

    to6 = lambda e: torch.from_numpy(np.ascontiguousarray(
        euler_to_6d(e).transpose(2, 0, 1), dtype=np.float32))[None].to(dev)
    keys = ["deg_all", "deg_obs", "deg_miss", "in_deg_obs"]
    res = {g: {k: [] for k in keys} for g in groups}
    ekeys = ["E_all", "E_obs", "E_miss", "in_E_obs"]
    num = {g: dict.fromkeys(ekeys, 0.0) for g in groups}   # sum of per-pixel error
    den = {g: dict.fromkeys(ekeys, 0.0) for g in groups}   # pixel count
    failed, t0, done = [], time.time(), 0

    for g, paths in groups.items():
        for p in paths:
            try:
                if npy_mode:
                    rel = os.path.relpath(p, os.path.join(a.test_root, g))
                    noisy, mask_b, clean = load_pair(p, os.path.join(a.clean_root, rel))
                else:
                    noisy, mask_b, clean = load_map(p)
                m = torch.from_numpy(mask_b.astype(np.float32))[None, None].to(dev)
                x6, gt = to6(noisy), to6(clean)
                pred = forward_tiled(model, torch.cat([x6, m], 1), torch, sym, sixd_to_matrix,
                                     tile=a.tile, overlap=a.overlap)
                miss, obs = m[:, 0], 1.0 - m[:, 0]
                d = lambda y, w=None: mean_disorientation_deg(y, gt, sym, weight=w).item()
                vals = [d(pred), d(pred, obs), d(pred, miss) if mask_b.any() else None, d(x6, obs)]
                if not all(v is None or np.isfinite(v) for v in vals):
                    raise ValueError(f"non-finite metric {vals}")
                for k, v in zip(keys, vals):
                    res[g][k].append(v)
                # pixel-pooled sums: region sum = region mean * region pixel count
                n_pix = float(mask_b.size)
                n_miss = float(mask_b.sum())
                n_obs = n_pix - n_miss
                for k, v, c in (("E_all", vals[0], n_pix), ("E_obs", vals[1], n_obs),
                                ("E_miss", vals[2], n_miss), ("in_E_obs", vals[3], n_obs)):
                    if v is not None and c > 0:
                        num[g][k] += v * c
                        den[g][k] += c
            except Exception as e:                                   # keep going
                failed.append(f"{p}: {type(e).__name__}: {e}")
            done += 1
            if done % 200 == 0 or done == total:
                print(f"  {done}/{total}  ({time.time() - t0:.0f}s)", flush=True)

    summary = {"ckpt": a.ckpt, "test_root": a.test_root, "clean_root": a.clean_root,
               "input_mode": "npy pairs" if npy_mode else "npz", "tile": a.tile,
               "overlap": a.overlap, "tta": None, "precision": "fp32",
               "blend": "linear taper, symmetry-aligned", "n_failed": len(failed),
               "groups": {}}
    E = lambda n_, d_: (n_ / d_) if d_ > 0 else None
    for g in groups:
        summary["groups"][g] = {k: stats(res[g][k]) for k in keys}
        summary["groups"][g].update({k: E(num[g][k], den[g][k]) for k in ekeys})
    summary["groups"]["ALL"] = {k: stats(sum((res[g][k] for g in groups), [])) for k in keys}
    summary["groups"]["ALL"].update({k: E(sum(num[g][k] for g in groups),
                                          sum(den[g][k] for g in groups)) for k in ekeys})

    fmt = lambda s: f"{s['mean']:.4f} ± {s['std']:.4f}" if s["n"] else "n/a"
    print(f"\n{'group':<8}{'n':>6}  {'deg_all':>17}  {'deg_obs':>17}  {'deg_miss':>17}  {'input deg_obs':>17}")
    for g, s in summary["groups"].items():
        print(f"{g:<8}{s['deg_all']['n']:>6}  {fmt(s['deg_all']):>17}  {fmt(s['deg_obs']):>17}  "
              f"{fmt(s['deg_miss']):>17}  {fmt(s['in_deg_obs']):>17}")
    fe = lambda v: "n/a" if v is None else f"{v:.4f}"
    print(f"\n{'group':<8}{'E_all':>10}{'E_obs':>10}{'E_miss':>10}{'input E_obs':>13}   (pixel-pooled)")
    for g, s in summary["groups"].items():
        print(f"{g:<8}{fe(s['E_all']):>10}{fe(s['E_obs']):>10}{fe(s['E_miss']):>10}{fe(s['in_E_obs']):>13}")
    if failed:
        print(f"\n[warn] {len(failed)} map(s) failed, first few:")
        for f in failed[:5]:
            print("   ", f)

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), "test_summary.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[info] wrote {out}")


if __name__ == "__main__":
    main()
