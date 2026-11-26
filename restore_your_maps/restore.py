#!/usr/bin/env python3
"""
Restore measured EBSD maps with the trained model: denoise the indexed pixels
and fill the unindexed ones. Input is the .npz written by make_model_input.py.

Inference is the same as in the paper (eval_test.py): overlapping 128 x 128
tiles (overlap 64 px), blended with symmetry-aware alignment, fp32. Maps of any
size work.

For each input <name>.npz, writes to --out_dir:
    <name>_restored.npz   restored (H, W, 3) Bunge Euler in RADIANS, mask (the
                          pixels that were unindexed and are now filled), noisy (input)
    <name>_restored.ctf   the original .ctf with the restored orientations (only when
                          the input was a .ctf; skipped with --no_ctf)

In the .ctf, Euler angles are written in degrees with phi2 in [0, 60) deg, as in
Oxford/HKL files for hexagonal phases. Filled pixels get the indexed phase id
and Error = 0; their Bands, MAD, BC and BS are left as in the input (Bands = 0),
so filled pixels can still be told apart from measured ones.

Usage (from the repo root):
    python restore_your_maps/restore.py \
        --input restore_your_maps/model_input \
        --ckpt  runs/final/l1_0.10_l2_0.03125_bf16/best.pt
"""
import argparse
import glob
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from eval_test import strip_prefixes, extract_state_dict, build_model, forward_tiled  # noqa: E402
from basic_scripts.euler_conversion import euler_to_6d, sixd_to_euler                  # noqa: E402


def to_ctf_convention(euler):
    """Euler (rad) -> phi1 in [0, 360), Phi in [0, 180], phi2 in [0, 60) deg.
    A 60 deg rotation about the hexagonal c axis only changes phi2, so this
    picks a symmetry-equivalent orientation."""
    e = euler.copy()
    e[..., 0] %= 2 * np.pi
    e[..., 2] %= np.pi / 3
    return e


def write_ctf(src, dst, euler, filled, phase_id):
    """Copy src .ctf to dst, replacing all Euler angles and setting Phase / Error
    for filled pixels. Keeps the header and line endings."""
    with open(src, newline="", errors="replace") as fh:
        lines = fh.read().splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("Phase\tX\tY")) + 1
    cols = lines[start - 1].rstrip("\r\n").split("\t")
    c = {k: j for j, k in enumerate(cols)}
    H, W = filled.shape
    deg = np.degrees(euler)
    for k in range(H * W):
        r, col = divmod(k, W)                      # X fastest: row = Y, column = X
        ln = lines[start + k]
        end = ln[len(ln.rstrip("\r\n")):]
        f = ln.rstrip("\r\n").split("\t")
        f[c["Euler1"]], f[c["Euler2"]], f[c["Euler3"]] = (f"{v:.4f}" for v in deg[r, col])
        if filled[r, col]:
            f[c["Phase"]] = str(phase_id)
            if "Error" in c:
                f[c["Error"]] = "0"
        lines[start + k] = "\t".join(f) + end
    with open(dst, "w", newline="") as fh:
        fh.writelines(lines)


def main():
    ap = argparse.ArgumentParser(description="Restore EBSD maps (.npz from make_model_input.py).")
    ap.add_argument("--input", required=True, help=".npz file or folder of .npz files")
    ap.add_argument("--ckpt", required=True, help="trained model, e.g. runs/final/l1_0.10_l2_0.03125_bf16/best.pt")
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "restored_maps"),
                    help="output folder (default: restore_your_maps/restored_maps)")
    ap.add_argument("--no_ctf", action="store_true", help="do not write .ctf files")
    ap.add_argument("--ctf_dir", default=None,
                    help="folder with the original .ctf files, if they moved since make_model_input.py")
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    a = ap.parse_args()

    import torch
    from ebsd_restormer.restormer_arch import Restormer
    from ebsd_restormer.loss_utility import HEX_SYM_OPS, sixd_to_matrix, mean_disorientation_deg

    dev = torch.device(a.device) if a.device else torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu")
    sym = HEX_SYM_OPS.to(dev)
    try:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(a.ckpt, map_location="cpu")
    model = build_model(strip_prefixes(extract_state_dict(ck)), Restormer, dev)

    files = sorted(glob.glob(os.path.join(a.input, "*.npz"))) if os.path.isdir(a.input) else [a.input]
    files = [f for f in files if not f.endswith("_restored.npz")]
    if not files:
        raise SystemExit(f"no .npz found in {a.input}")
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"[info] device={dev}  tile={a.tile} overlap={a.overlap}  fp32  maps={len(files)}")

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        with np.load(path) as z:
            noisy = z["noisy"].astype(np.float32)
            mask = z["mask"].astype(bool)
            src = str(z["source"]) if "source" in z.files else None
            pid = int(z["phase_id"]) if "phase_id" in z.files else 1

        x6 = torch.from_numpy(np.ascontiguousarray(euler_to_6d(noisy).transpose(2, 0, 1)))[None].to(dev)
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(dev)
        pred = forward_tiled(model, torch.cat([x6, m], 1), torch, sym, sixd_to_matrix,
                             tile=a.tile, overlap=a.overlap)
        obs = 1.0 - m[:, 0]
        change = mean_disorientation_deg(pred, x6, sym, weight=obs).item() if (~mask).any() else float("nan")

        restored = to_ctf_convention(sixd_to_euler(pred[0].permute(1, 2, 0).cpu().numpy())).astype(np.float32)

        out_npz = os.path.join(a.out_dir, name + "_restored.npz")
        np.savez_compressed(out_npz, restored=restored, mask=mask, noisy=noisy,
                            source=src or "")
        msg = (f"{name}: {mask.shape[0]} x {mask.shape[1]} px, filled {mask.sum()} unindexed px "
               f"({100 * mask.mean():.2f}%), mean change on measured px "
               f"{change:.3f} deg\n  -> {out_npz}")

        if not a.no_ctf and not (src or "").lower().endswith(".ctf"):
            msg += "\n  (input was not a .ctf: no .ctf written)"
        elif not a.no_ctf:
            ctf = src
            if a.ctf_dir and src:
                ctf = os.path.join(a.ctf_dir, os.path.basename(src))
            if ctf and os.path.isfile(ctf):
                out_ctf = os.path.join(a.out_dir, name + "_restored.ctf")
                write_ctf(ctf, out_ctf, restored, mask, pid)
                msg += f"\n  -> {out_ctf}"
            else:
                msg += f"\n  [warn] source .ctf not found ({ctf}); use --ctf_dir. No .ctf written."
        print(msg)


if __name__ == "__main__":
    main()
