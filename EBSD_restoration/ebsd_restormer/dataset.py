#!/usr/bin/env python3
"""
PyTorch dataset for EBSD restoration patches.

Each .npz file must contain:
    clean : (H, W, 3) Euler angles
    noisy : (H, W, 3) Euler angles
    mask  : (H, W), where 1/True means missing

Each dataset item contains:
    noisy : (6, H, W)
    clean : (6, H, W)
    mask  : (1, H, W)
    path  : source file path
"""
from pathlib import Path
import sys

# Make the repo root importable so `from basic_scripts...` resolves even when
# this file is run directly (python ebsd_restormer/dataset.py). When imported as
# part of the ebsd_restormer package the repo root is already on sys.path.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from basic_scripts.euler_conversion import euler_to_6d


def euler_to_tensor(euler_map: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) Euler angles to a (6, H, W) float tensor."""
    sixd = euler_to_6d(euler_map.astype(np.float32))
    sixd = np.ascontiguousarray(sixd.transpose(2, 0, 1))
    return torch.from_numpy(sixd)


def _read_alpha(data, src):
    """Pull (alpha_right, alpha_down, tau) ."""
    alpha_keys = {"alpha_right", "alpha_down"} - set(data.files)
    if alpha_keys:
        raise KeyError(
            f"{src} is missing precomputed arrays: {sorted(alpha_keys)}. "
            f"Run data_generator/compute_alpha.py first."
        )
    tau = data["tau"] if "tau" in data.files else None
    return data["alpha_right"], data["alpha_down"], tau


class EBSDPatchDataset(Dataset):
    def __init__(self, root, halfwidths=None, cache=False, load_alpha=False,
                 alpha_root=None, subset_frac=None, subset_seed=0):
        self.root = Path(root)
        # When True, also load the precomputed Term-2 edge weights
        # (alpha_right/alpha_down + tau) written by
        # data_generator/compute_alpha.py.
        #   alpha_root is None -> weights live inside each patch .npz (in-place).
        #   alpha_root given   -> weights live in a SEPARATE folder that mirrors
        #                         the patch tree; for a patch at root/<rel> the
        #                         alpha .npz is alpha_root/<rel>.
        self.load_alpha = load_alpha
        self.alpha_root = Path(alpha_root) if alpha_root is not None else None
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset folder not found: {self.root}")
        if self.alpha_root is not None and not self.alpha_root.is_dir():
            raise FileNotFoundError(f"alpha_root folder not found: {self.alpha_root}")

        if halfwidths is None:
            self.paths = sorted(self.root.rglob("*.npz"))
        else:
            self.paths = sorted(
                path
                for hw in halfwidths
                for path in (self.root / f"dvp{int(hw):02d}").rglob("*.npz")
            )
        if not self.paths:
            raise FileNotFoundError(f"No .npz files found under {self.root}")

        # Optional stratified subsample for hyperparameter search: keep a fixed,
        # seeded `subset_frac` of the patches SEPARATELY within each dvp folder,
        # so every corruption regime stays represented in the same proportion and
        # every run/trial sees the identical subset (fair lambda1/lambda2 compare).
        if subset_frac is not None and 0.0 < subset_frac < 1.0:
            import random as _random
            groups = {}
            for path in self.paths:
                try:
                    key = path.relative_to(self.root).parts[0]   # e.g. 'dvp08'
                except (ValueError, IndexError):
                    key = ""
                groups.setdefault(key, []).append(path)
            rng = _random.Random(subset_seed)
            kept = []
            for key in sorted(groups):
                grp = sorted(groups[key])
                rng.shuffle(grp)
                n = max(1, int(round(len(grp) * subset_frac)))
                kept.extend(grp[:n])
            self.paths = sorted(kept)

        self.cache = (
            [self._load(path, self.load_alpha, self.root, self.alpha_root)
             for path in self.paths]
            if cache
            else None
        )

    def __len__(self):
        return len(self.paths)

    @staticmethod
    def _load(path, load_alpha=False, root=None, alpha_root=None):
        with np.load(path) as data:
            missing_keys = {"clean", "noisy", "mask"} - set(data.files)
            if missing_keys:
                raise KeyError(
                    f"{path} is missing arrays: {sorted(missing_keys)}"
                )
            clean = data["clean"]
            noisy = data["noisy"]
            mask = data["mask"]

            alpha_right = alpha_down = tau = None
            if load_alpha and alpha_root is None:
                # in-place: alpha lives inside the patch .npz
                alpha_right, alpha_down, tau = _read_alpha(data, path)

        if load_alpha and alpha_root is not None:
            # separate folder: mirror the relative path under alpha_root
            alpha_path = Path(alpha_root) / Path(path).relative_to(root)
            if not alpha_path.is_file():
                raise FileNotFoundError(
                    f"missing alpha sidecar for {path}: expected {alpha_path}. "
                    f"Run data_generator/compute_alpha.py --out_root <alpha_root>."
                )
            with np.load(alpha_path) as adata:
                alpha_right, alpha_down, tau = _read_alpha(adata, alpha_path)

        if clean.ndim != 3 or clean.shape[-1] != 3:
            raise ValueError(f"Invalid clean shape in {path}: {clean.shape}")
        if noisy.shape != clean.shape:
            raise ValueError(
                f"Clean/noisy shape mismatch in {path}: "
                f"{clean.shape} vs {noisy.shape}"
            )
        if mask.shape != clean.shape[:2]:
            raise ValueError(
                f"Invalid mask shape in {path}: {mask.shape}"
            )

        item = {
            "noisy": euler_to_tensor(noisy),
            "clean": euler_to_tensor(clean),
            "mask": torch.from_numpy(
                np.ascontiguousarray(mask.astype(np.float32)[None])
            ),
            "path": str(path),
        }
        if load_alpha:
            item["alpha_right"] = torch.from_numpy(
                np.ascontiguousarray(alpha_right.astype(np.float32)))
            item["alpha_down"] = torch.from_numpy(
                np.ascontiguousarray(alpha_down.astype(np.float32)))
            if tau is not None:
                item["tau"] = torch.tensor(float(tau), dtype=torch.float32)
        return item

    def __getitem__(self, index):
        if self.cache is not None:
            return self.cache[index]
        return self._load(self.paths[index], self.load_alpha,
                          self.root, self.alpha_root)


def make_dataloader(
    root,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    halfwidths=None,
    cache=False,
    load_alpha=False,
    alpha_root=None,
    **kwargs,
):
    dataset = EBSDPatchDataset(
        root=root,
        halfwidths=halfwidths,
        cache=cache,
        load_alpha=load_alpha,
        alpha_root=alpha_root,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        **kwargs,
    )

