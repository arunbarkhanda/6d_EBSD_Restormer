#!/usr/bin/env python3
"""
Training script for the final model (bf16 forward pass, loss computed in fp32).

Trains a Restormer to restore EBSD orientation maps:
    input  : noisy 6D orientation + missing-pixel mask (7 channels)
    output : restored 6D orientation (6 channels)

Loss (losses.three_term_loss):
    term 1 : fidelity on observed pixels
    term 2 : edge-weighted TV regularizer (alpha weights)
    term 3 : fidelity on missing pixels

Alpha weights for term 2 are either computed on the fly as exp(-d / tau) with a
fixed --tau, or loaded per patch with --use_precomputed_alpha (written by
data_generator/compute_alpha.py; --tau is then ignored).

Example (precomputed alpha, as used in the paper):
    python -m ebsd_restormer.train \
        --train_data     data_generator/data/patches/training \
        --val_data       data_generator/data/patches/validation \
        --use_precomputed_alpha \
        --alpha_root     data_generator/data/alpha/training \
        --val_alpha_root data_generator/data/alpha/validation \
        --amp --out_dir runs/exp1
"""

from __future__ import annotations

# Allow running this file directly (python ebsd_restormer/train.py)
# as well as with -m: add the repo root to sys.path so the relative imports work.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
    __package__ = "ebsd_restormer"

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from .dataset import EBSDPatchDataset
from .losses import three_term_loss
from .loss_utility import (
    CUBIC_SYM_OPS,
    HEX_SYM_OPS,
    mean_disorientation_deg,
)
from .restormer_arch import Restormer


def build_scheduler(optimizer, args):
    """Optional linear warmup followed by cosine decay."""
    minimum_lr = args.lr * args.min_lr_ratio
    if args.warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=minimum_lr,
        )
    warmup_epochs = min(args.warmup_epochs, args.epochs - 1)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=args.warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - warmup_epochs,
        eta_min=minimum_lr,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def run_epoch(
    model,
    loader,
    sym_ops,
    device,
    args,
    optimizer=None,
    scaler=None,
):
    """Run one training or validation epoch."""
    training = optimizer is not None
    model.train(training)

    totals = {
        "loss": 0.0,
        "L_obs": 0.0,
        "L_alpha": 0.0,
        "L_inpaint": 0.0,
        "deg_all": 0.0,
        "deg_miss": 0.0,
    }
    sample_count = 0

    # AMP is enabled only for CUDA.
    use_amp = args.amp and device.type == "cuda"

    with torch.set_grad_enabled(training):

        progress = tqdm(
            loader,
            desc="Train" if training else "Valid",
            leave=False,
        )
        
        for batch in progress:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            model_input = torch.cat((noisy, mask), dim=1)

            # Precomputed Term-2 edge weights (present only when the dataset was
            # built with load_alpha=True). None -> loss recomputes alpha from
            # the scalar tau on the fly.
            alpha_right = (batch["alpha_right"].to(device, non_blocking=True)
                           if "alpha_right" in batch else None)
            alpha_down = (batch["alpha_down"].to(device, non_blocking=True)
                          if "alpha_down" in batch else None)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                enabled=use_amp,
                dtype=torch.bfloat16,
            ):
                prediction = model(model_input)

            # Loss geometry (Gram-Schmidt normalize + sqrt chordal distance) is
            # numerically delicate; run it in fp32 so the eps guards stay valid
            # even under --amp. The network forward above keeps AMP.
            with torch.autocast(device_type=device.type, enabled=False):
                loss, components = three_term_loss(
                    prediction.float(),
                    clean.float(),
                    mask=mask,
                    noisy_sixd=noisy.float(),
                    sym_ops=sym_ops,
                    lambda1=args.lambda1,
                    lambda2=args.lambda2,
                    tau=args.tau,
                    alpha_right=alpha_right.float() if alpha_right is not None else None,
                    alpha_down=alpha_down.float() if alpha_down is not None else None,
                    return_components=True,
                )

            if training:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.grad_clip,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.grad_clip,
                    )
                    optimizer.step()

            batch_size = noisy.shape[0]
            sample_count += batch_size
            totals["loss"] += loss.item() * batch_size
            totals["L_obs"] += components["L_obs"].item() * batch_size
            totals["L_alpha"] += components["L_alpha"].item() * batch_size
            totals["L_inpaint"] += (
                components["L_inpaint"].item() * batch_size
            )
            totals["deg_all"] += (
                mean_disorientation_deg(
                    prediction,
                    clean,
                    sym_ops,
                ).item()
                * batch_size
            )
            totals["deg_miss"] += (
                mean_disorientation_deg(
                    prediction,
                    clean,
                    sym_ops,
                    weight=mask[:, 0],
                ).item()
                * batch_size
            )

            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                obs=f"{components['L_obs'].item():.4f}",
                tv=f"{components['L_alpha'].item():.4f}",
                inp=f"{components['L_inpaint'].item():.4f}",
            )

    if sample_count == 0:
        raise RuntimeError("The DataLoader produced no batches.")

    return {
        name: value / sample_count
        for name, value in totals.items()
    }


def make_loaders(args, device):
    """Create the training and validation DataLoaders."""
    # Two ways to obtain a validation set:
    #   (a) --val_data points at a SEPARATE patches folder (preferred): train on
    #       all of --train_data, validate on all of --val_data. No overlap by design.
    #   (b) no --val_data: carve a random --val_frac slice out of --train_data.
    if args.val_data:
        train_set = EBSDPatchDataset(
            args.train_data,
            halfwidths=args.halfwidths,
            cache=args.cache,
            load_alpha=args.use_precomputed_alpha,
            alpha_root=args.alpha_root,
            subset_frac=args.subset_frac,
            subset_seed=args.subset_seed,
        )
        val_set = EBSDPatchDataset(
            args.val_data,
            halfwidths=args.halfwidths,
            cache=args.cache,
            load_alpha=args.use_precomputed_alpha,
            alpha_root=args.val_alpha_root or args.alpha_root,
            subset_frac=args.val_subset_frac,
            subset_seed=args.subset_seed,
        )
        train_size, val_size = len(train_set), len(val_set)
    else:
        dataset = EBSDPatchDataset(
            args.train_data,
            halfwidths=args.halfwidths,
            cache=args.cache,
            load_alpha=args.use_precomputed_alpha,
            alpha_root=args.alpha_root,
            subset_frac=args.subset_frac,
            subset_seed=args.subset_seed,
        )
        if not 0.0 <= args.val_frac < 1.0:
            raise ValueError("--val_frac must satisfy 0 <= val-frac < 1.")

        val_size = round(len(dataset) * args.val_frac)
        train_size = len(dataset) - val_size
        if train_size == 0:
            raise ValueError("The training split is empty.")

        if val_size:
            generator = torch.Generator().manual_seed(args.seed)
            train_set, val_set = random_split(
                dataset,
                [train_size, val_size],
                generator=generator,
            )
        else:
            train_set = dataset
            val_set = None

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    # Keep workers alive between epochs and let each stage extra batches ahead.
    # persistent_workers/prefetch_factor are only legal when num_workers > 0.
    # (Patches are a fixed 128x128; this is harmless when GPU-bound, and helps
    # once the model is cheap enough that data feeding matters, e.g. dim=48.)
    if args.num_workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 4
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=False,
        **loader_options,
    )
    val_loader = (
        DataLoader(
            val_set,
            shuffle=False,
            **loader_options,
        )
        if val_set is not None
        else None
    )
    return train_loader, val_loader, train_size, val_size


def make_model(args, device):
    """Construct the Restormer."""
    return Restormer(
        inp_channels=7,
        out_channels=6,
        dim=args.dim,
        num_blocks=args.num_blocks,
        num_refinement_blocks=args.num_refinement_blocks,
        heads=args.heads,
        ffn_expansion_factor=args.ffn_expansion_factor,
    ).to(device)


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best,
    args,
):
    """Save all state required to resume training."""
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best": best,
        "args": vars(args),
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
):
    """Restore training state and return the next epoch and best loss."""
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    next_epoch = checkpoint["epoch"] + 1
    best = checkpoint.get("best", float("inf"))
    return next_epoch, best


def write_metrics_json(path, args, extra):
    """Atomically write a small JSON summary of a run into out_dir.

    Lets a sweep pick the winning (lambda1, lambda2) straight from these files
    (see collect_sweep.py) instead of scraping the Slurm logs. Rewritten every
    epoch so a killed/timed-out run still leaves its best-so-far numbers.
    """
    import json
    import os

    payload = {
        "lambda1": args.lambda1,
        "lambda2": args.lambda2,
        "tau": args.tau,
        "use_precomputed_alpha": bool(args.use_precomputed_alpha),
        "symmetry": args.symmetry,
        "seed": args.seed,
        "out_dir": str(args.out_dir),
    }
    payload.update(extra)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(tmp, path)


def format_metrics(prefix, metrics):
    return (
        f"{prefix} loss {metrics['loss']:.4f} "
        f"(obs {metrics['L_obs']:.4f} "
        f"tv {metrics['L_alpha']:.4f} "
        f"inp {metrics['L_inpaint']:.4f}) "
        f"deg_all {metrics['deg_all']:.2f} "
        f"deg_miss {metrics['deg_miss']:.2f}"
    )


def main():
    args = parse_args()
    # Seed every RNG so a run is fully reproducible for a given --seed.
    import random as _random
    import numpy as _np
    _random.seed(args.seed)
    _np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.fast:
        # Fixed 128x128 patches: let cuDNN pick the fastest conv algorithms and
        # allow TF32 matmuls. Faster, at the cost of strict run-to-run determinism.
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_size, val_size = make_loaders(
        args,
        device,
    )
    model = make_model(args, device)
    # Handle to the underlying module so checkpoints are saved WITHOUT the
    # torch.compile "_orig_mod." key prefix -> they stay loadable by an
    # uncompiled model (e.g. at inference). compile shares the same parameters,
    # so the optimizer below (built on model.parameters()) is unaffected.
    core_model = model
    if args.compile:
        if hasattr(torch, "compile"):
            model = torch.compile(model)
            print("torch.compile: enabled (fixed 128x128 patches)")
        else:
            print("torch.compile: unavailable (needs torch>=2.0); running uncompiled")
    sym_ops = (
        CUBIC_SYM_OPS
        if args.symmetry == "cubic"
        else HEX_SYM_OPS
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(optimizer, args)
    use_amp = args.amp and device.type == "cuda"
    scaler = None  # bf16 autocast needs no GradScaler (bf16 has no fp16-style underflow)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    print(
        f"device={device}  "
        f"train={train_size}  "
        f"val={val_size}  "
        f"batches={len(train_loader)}"
    )
    print(
        f"parameters={parameter_count / 1e6:.2f}M  "
        f"symmetry={args.symmetry}"
    )

    start_epoch = 0
    best_loss = float("inf")
    # Best (lowest) symmetry-reduced disorientation angles seen so far. These
    # are lambda-independent, so they -- not the loss -- are what a sweep uses
    # to compare (lambda1, lambda2) settings. Tracked on the validation set when
    # there is one, otherwise on the training set.
    metrics_source = "val" if val_loader is not None else "train"
    best_deg_all = float("inf")
    best_deg_all_epoch = -1
    deg_miss_at_best_deg_all = float("inf")
    best_deg_miss = float("inf")
    best_deg_miss_epoch = -1
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {resume_path}"
            )
        start_epoch, best_loss = load_checkpoint(
            resume_path,
            core_model,
            optimizer,
            scheduler,
            scaler,
            device,
        )
        print(
            f"resumed from {resume_path} "
            f"at epoch {start_epoch}"
        )

    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = run_epoch(
            model,
            train_loader,
            sym_ops,
            device,
            args,
            optimizer=optimizer,
            scaler=scaler,
        )
        message = (
            f"epoch {epoch:03d}  "
            f"lr {current_lr:.2e}  "
            f"{format_metrics('train', train_metrics)}"
        )
        if val_loader is not None:
            val_metrics = run_epoch(
                model,
                val_loader,
                sym_ops,
                device,
                args,
            )
            selected_loss = val_metrics["loss"]
            message += f" | {format_metrics('val', val_metrics)}"
        else:
            selected_loss = train_metrics["loss"]

        scheduler.step()

        improved = selected_loss < best_loss
        if improved:
            best_loss = selected_loss
        # Both checkpoints now contain the current best value.
        save_checkpoint(
            output_dir / "last.pt",
            core_model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_loss,
            args,
        )
        if improved:
            save_checkpoint(
                output_dir / "best.pt",
                core_model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_loss,
                args,
            )

        # Track the best (lowest) disorientation angles for sweep selection.
        selected_metrics = (
            val_metrics if val_loader is not None else train_metrics
        )
        deg_all = selected_metrics["deg_all"]
        deg_miss = selected_metrics["deg_miss"]
        if deg_all < best_deg_all:
            best_deg_all = deg_all
            best_deg_all_epoch = epoch
            deg_miss_at_best_deg_all = deg_miss
        if deg_miss < best_deg_miss:
            best_deg_miss = deg_miss
            best_deg_miss_epoch = epoch

        # Rewrite the run summary every epoch (atomic), so a run that is killed
        # or times out still leaves its best-so-far numbers behind.
        write_metrics_json(
            output_dir / "metrics.json",
            args,
            {
                "metrics_source": metrics_source,
                "epochs_completed": epoch + 1,
                "epochs_target": args.epochs,
                "best_deg_all": best_deg_all,
                "best_deg_all_epoch": best_deg_all_epoch,
                "deg_miss_at_best_deg_all": deg_miss_at_best_deg_all,
                "best_deg_miss": best_deg_miss,
                "best_deg_miss_epoch": best_deg_miss_epoch,
                "best_selected_loss": best_loss,
                "final_deg_all": deg_all,
                "final_deg_miss": deg_miss,
            },
        )

        elapsed = time.time() - start_time
        print(f"{message}  ({elapsed:.1f}s)", flush=True)
        if improved:
            print(f"  saved best checkpoint: {best_loss:.4f}")

    print("Training complete.")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train EBSD Restormer."
    )
    # Data
    parser.add_argument("--train_data", required=True)
    parser.add_argument(
        "--val_data",
        help="Optional separate validation patches folder. If set, validation "
             "uses this folder in full and --val_frac is ignored.",
    )
    parser.add_argument("--out_dir", default="runs/exp1")
    parser.add_argument("--halfwidths", type=int, nargs="+")
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--subset_frac", type=float, default=None,
                        help="Use only this stratified-by-dvp fraction of the "
                             "TRAINING patches (e.g. 0.2). Seeded and fixed across "
                             "epochs and runs -- for hyperparameter search.")
    parser.add_argument("--subset_seed", type=int, default=0,
                        help="Seed for --subset_frac / --val_subset_frac sampling. "
                             "Keep fixed so every sweep trial sees the same subset.")
    parser.add_argument("--val_subset_frac", type=float, default=None,
                        help="Optional stratified fraction of VALIDATION patches. "
                             "Default: full val (more reliable ranking metric).")
    # Model
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument(
        "--num_blocks",
        type=int,
        nargs="+",
        default=[4, 6, 6, 8],
    )
    parser.add_argument(
        "--num_refinement_blocks",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--heads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )
    parser.add_argument(
        "--ffn_expansion_factor",
        type=float,
        default=2.66,
    )
    # Loss
    parser.add_argument(
        "--symmetry",
        choices=("hex", "cubic"),
        default="hex",
    )
    parser.add_argument("--lambda1", type=float, default=1e-2)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.15,
                        help="scalar fallback tau for Term 2, used only when "
                             "--use_precomputed_alpha is NOT set")
    parser.add_argument(
        "--use_precomputed_alpha",
        action="store_true",
        help="Load per-patch alpha_right/alpha_down written by "
             "data_generator/compute_alpha.py and use them in Term 2 "
             "(instead of recomputing alpha from --tau each step).",
    )
    parser.add_argument(
        "--alpha_root",
        default=None,
        help="Separate alpha folder mirroring --train_data (as written by "
             "compute_alpha.py --out_root). Omit if alpha is stored in-place "
             "inside the patches.",
    )
    parser.add_argument(
        "--val_alpha_root",
        default=None,
        help="Separate alpha folder mirroring --val_data. Defaults to "
             "--alpha_root; only needed when --val_data is a distinct tree.",
    )
    # Optimization
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.01)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument(
        "--warmup_start_factor",
        type=float,
        default=0.01,
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA mixed precision.",
    )
    # Runtime
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--compile", action="store_true",
                        help="Wrap the model in torch.compile (math-identical; fuses "
                             "kernels for fixed 128x128 patches). Needs torch>=2.0.")
    parser.add_argument("--fast", action="store_true",
                        help="Enable cudnn.benchmark + TF32 (faster on fixed-size "
                             "patches; gives up strict determinism).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu", "mps"),
    )
    parser.add_argument("--resume")
    return parser.parse_args()


if __name__ == "__main__":
    main()
