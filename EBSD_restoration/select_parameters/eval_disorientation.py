#!/usr/bin/env python3
"""
Evaluate saved sweep checkpoints on the validation subset used during the sweep.

Each run's best.pt contains the model weights and the training arguments, so the
model and the exact validation subset are rebuilt without retraining. Errors are
reported over all, observed (mask == 0) and missing (mask == 1) pixels, in two ways:
    deg_*  mean over batches (matches the values logged during training)
    E_*    pooled over all pixels:
           E_region = sum_maps sum_{pix in region} delta / sum_maps |region|

Runs in fp32 by default; pass --amp to reproduce the training-time numbers exactly
(the difference is about 1e-3 deg and does not change the ranking).

The validation data path is read from the checkpoint, so run this on the machine
that has that data.

Examples (from the repo root):
    python select_hyperparameters/eval_disorientation.py runs/seedsweep/*
    python select_hyperparameters/eval_disorientation.py --ckpt last.pt runs/sweep/* --out results.csv

Writes a CSV (default: deg_obs_results.csv) and prints a table.
"""

import os, sys, glob, csv, argparse
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.utils.data import DataLoader

from ebsd_restormer.train_lambda_sweep import make_model
from ebsd_restormer.dataset import EBSDPatchDataset
from ebsd_restormer.loss_utility import mean_disorientation_deg


# ---------------------------------------------------------------------------
# Fixed validation-subset parameters -- MUST match the sweep / seed runs.
# The 10% validation subset is chosen by SUBSET_SEED (deterministic), so these
# pin the exact same val pixels every run was evaluated on during training.
# ---------------------------------------------------------------------------
SUBSET_SEED = 42        # seed that selects which patches form the val subset
VAL_SUBSET_FRAC = 0.1   # fraction of validation_data used (val_subset_frac)


def strip_compile_prefix(state_dict):
    out = {}
    for k, v in state_dict.items():
        out[k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k] = v
    return out


@torch.no_grad()
def evaluate(run_dir, ckpt_name, device, use_amp):
    ckpt_path = os.path.join(run_dir, ckpt_name)
    if not os.path.isfile(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = SimpleNamespace(**ckpt["args"])

    ckpt_seed = getattr(args, "subset_seed", None)
    ckpt_frac = getattr(args, "val_subset_frac", None)
    if ckpt_seed is not None and ckpt_seed != SUBSET_SEED:
        print(f"  [warn] {run_dir}: trained subset_seed={ckpt_seed} != "
              f"eval SUBSET_SEED={SUBSET_SEED}")
    if ckpt_frac is not None and ckpt_frac != VAL_SUBSET_FRAC:
        print(f"  [warn] {run_dir}: trained val_subset_frac={ckpt_frac} != "
              f"eval VAL_SUBSET_FRAC={VAL_SUBSET_FRAC}")
    model = make_model(args, device)
    model.load_state_dict(strip_compile_prefix(ckpt["model"]))
    model.eval()

    # Same validation subset the sweep used (val_subset_frac + subset_seed).
    val_set = EBSDPatchDataset(
        args.val_data,
        halfwidths=getattr(args, "halfwidths", None),
        cache=getattr(args, "cache", False),
        load_alpha=getattr(args, "use_precomputed_alpha", False),
        alpha_root=getattr(args, "val_alpha_root", None) or getattr(args, "alpha_root", None),
        subset_frac=VAL_SUBSET_FRAC,
        subset_seed=SUBSET_SEED,
    )
    loader = DataLoader(val_set, batch_size=getattr(args, "batch_size", 16),
                        shuffle=False, num_workers=getattr(args, "num_workers", 8),
                        pin_memory=(device.type == "cuda"))

    # (a) per-patch mean of batch means -- reproduces the training-time deg_* values.
    tot = {"deg_all": 0.0, "deg_miss": 0.0, "deg_obs": 0.0}
    # (b) EXACT pixel-pooled sums for the E_* formula:
    #     E_region = sum_maps sum_{pix in region} delta  /  sum_maps |region|
    #     (every pixel weighted equally; this is the collaborator's E_miss).
    num = {"all": 0.0, "obs": 0.0, "miss": 0.0}
    den = {"all": 0.0, "obs": 0.0, "miss": 0.0}
    n = 0
    for batch in loader:
        noisy = batch["noisy"].to(device, non_blocking=True)
        clean = batch["clean"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        model_input = torch.cat((noisy, mask), dim=1)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(model_input)
        bs = noisy.shape[0]
        m = mask[:, 0]
        da = mean_disorientation_deg(pred, clean).item()
        dm = mean_disorientation_deg(pred, clean, weight=m).item()
        do = mean_disorientation_deg(pred, clean, weight=(1.0 - m)).item()
        # (a) mean-of-batch-means, weighted by patch count (unchanged)
        tot["deg_all"]  += da * bs
        tot["deg_miss"] += dm * bs
        tot["deg_obs"]  += do * bs
        n += bs
        # (b) exact pixel pool: sum(delta over region) = mean * |region|
        n_pix  = float(m.numel())        # all pixels this batch (bs*H*W)
        n_miss = float(m.sum().item())   # missing-pixel count
        n_obs  = n_pix - n_miss          # observed-pixel count
        num["all"]  += da * n_pix;  den["all"]  += n_pix
        num["miss"] += dm * n_miss; den["miss"] += n_miss
        num["obs"]  += do * n_obs;  den["obs"]  += n_obs
    return {
        "lambda1": getattr(args, "lambda1", None),
        "lambda2": getattr(args, "lambda2", None),
        "deg_all": tot["deg_all"] / n,
        "deg_miss": tot["deg_miss"] / n,
        "deg_obs": tot["deg_obs"] / n,
        # exact pixel-pooled E_* (matches the E_miss formula exactly):
        "E_all":  num["all"]  / den["all"]  if den["all"]  > 0 else float("nan"),
        "E_obs":  num["obs"]  / den["obs"]  if den["obs"]  > 0 else float("nan"),
        "E_miss": num["miss"] / den["miss"] if den["miss"] > 0 else float("nan"),
        "n_val": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--amp", action="store_true", help="use AMP to match training-time numbers")
    ap.add_argument("--out", default="deg_obs_results.csv")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for rd in a.run_dirs:
        if not os.path.isdir(rd):
            continue
        try:
            r = evaluate(rd, a.ckpt, device, a.amp)
        except Exception as e:
            print(f"[skip] {rd}: {e}")
            continue
        if r is None:
            print(f"[skip] {rd}: no {a.ckpt}")
            continue
        r["run"] = rd
        rows.append(r)
        print(f"l1={r['lambda1']:<6g} l2={r['lambda2']:<10g}  "
              f"deg_all={r['deg_all']:.3f}  deg_obs={r['deg_obs']:.3f}  deg_miss={r['deg_miss']:.3f}"
              f"   |  E_obs={r['E_obs']:.3f}  E_miss={r['E_miss']:.3f}  (n_val={r['n_val']})")

    rows.sort(key=lambda x: x["deg_all"])
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lambda1", "lambda2", "deg_all", "deg_obs", "deg_miss", "E_all", "E_obs", "E_miss", "n_val", "run"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {a.out} ({len(rows)} runs).")


if __name__ == "__main__":
    main()
