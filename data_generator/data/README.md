# data

All datasets live in this folder. It starts empty; the scripts in `data_generator/`
fill it. Only this README is on GitHub; the data itself is not.

The data is built in four steps, each writing one subfolder:

1. **`clean_data/`**: download the synthetic clean maps from Zenodo (https://doi.org/10.5281/zenodo.24772130)
   (see [`clean_maps_generator/README.md`](../clean_maps_generator/README.md)), or generate
   your own with DREAM.3D. These are the ground truth.
2. **`dvp_data/`**: add DVP orientation noise to every clean map, at several noise levels
   (halfwidths 2, 4, 8, 12), with `noise_generator/add_dvp_noise.py`, plus a noise-free `dvp00/` copy of the
   clean maps.
3. **`patches/`**: cut matching patches from the clean and noisy maps and add the other
   damage (misindexed pixels and missing data), with `preprocess_data.py`. Each patch
   stores the clean target, the damaged input and the missing-pixel mask.
4. **`alpha/`**: precompute the edge weights used by the loss function's smoothness term,
   with `compute_alpha.py`. They tell the loss to smooth inside grains but not across
   grain boundaries.

**Training reads only `patches/` and `alpha/`** (both `training/` and `validation/`).
The `training/` and `validation/` parts of `clean_data/` and `dvp_data/` are only needed
to build them, so they can be deleted afterwards to save space.

---

## Folder structure

```
data_generator/data/
├── clean_data/                  # 1. clean maps (download)
│   ├── training/
│   │   └── 00001_02000/         #    subfolders are optional
│   │       ├── 1.npy
│   │       ├── 2.npy
│   │       └── ...
│   ├── validation/
│   └── testing/
│       └── test0001_2000/
│           ├── test0001.npy
│           └── ...
│
├── dvp_data/                    # 2. clean maps + DVP orientation noise
│   ├── training/
│   │   ├── dvp00/               #    no noise (copy of clean_data/training)
│   │   ├── dvp02/               #    one folder per noise halfwidth
│   │   │   └── 00001_02000/
│   │   │       ├── 1.npy        #    same file names as clean_data/
│   │   │       └── ...
│   │   ├── dvp04/
│   │   ├── dvp08/
│   │   └── dvp12/
│   ├── validation/              #    same layout
│   └── testing/                 #    same layout
│
├── patches/                     # 3. (clean, noisy, mask) samples
│   ├── training/                #    -> --train_data
│   │   ├── dvp00/
│   │   │   └── 00001_02000/
│   │   │       ├── 1_p0.npz     #    _p0, _p1 = patches cut from the same map
│   │   │       ├── 1_p1.npz
│   │   │       └── ...
│   │   ├── dvp02/
│   │   └── ...
│   ├── validation/              #    -> --val_data
│   └── test_missing_blocks/     #    test sets (any name), whole 256 * 256 maps
│       ├── dvp00/
│       │   └── test0001_2000/
│       │       ├── test0001_p0.npz
│       │       └── ...
│       └── ...
│
└── alpha/                       # 4. edge weights for the loss, one file per patch
    ├── training/                #    -> --alpha_root      (mirrors patches/training/)
    └── validation/              #    -> --val_alpha_root  (mirrors patches/validation/)
```

Subfolders inside a split (for example `training/00001_02000/`) are allowed; every
script searches recursively and keeps the same subfolders in its output.

---

## What each step makes

| Folder | Made by | Contents |
|---|---|---|
| `clean_data/` | download or DREAM.3D ([`clean_maps_generator/README.md`](../clean_maps_generator/README.md)) | Clean maps |
| `dvp_data/` | `noise_generator/add_dvp_noise.py` | Clean maps with DVP noise, one folder per halfwidth, plus `dvp00/`, a copy of the clean maps |
| `patches/training`, `patches/validation` | `preprocess_data.py` | 128 * 128 patches with random misindexing and missing data |
| `patches/<test set>` | `preprocess_test_data.py` | Whole 256 * 256 maps; the same missing pixels at every noise level |
| `alpha/` | `compute_alpha.py` | Edge weights for each patch in `patches/` |

The commands are in Section 5 of the main [README](../../README.md#5-train-your-own-model).

---

## File formats

All angles are Bunge Euler angles in **radians**, stored as `float32`.

**`clean_data/*.npy`, `dvp_data/**/*.npy`**: one map, shape `(H, W, 3)`, for example `(256, 256, 3)`.

**`patches/**/*.npz`**: one sample, with `P` = patch size (128 for training, 256 for test sets):

| Key | Shape | Meaning |
|---|---|---|
| `clean` | `(P, P, 3)` | ground-truth orientations |
| `noisy` | `(P, P, 3)` | damaged input (DVP noise + misindexing + missing data) |
| `mask` | `(P, P)` | `1` / `True` = missing pixel, `0` = observed |
| `mis_frac`, `unindexed_frac`, `boundary_frac`, `num_squares`, `num_strips` | scalars | corruption levels used for this patch (for reference only) |

**`alpha/**/*.npz`**: edge weights for the patch with the same name in `patches/`.
`alpha_right` (P × P−1) holds one weight per pixel and its right neighbour, and
`alpha_down` (P−1 × P) holds one per pixel and the one below; together they cover every
neighbouring pair once. Weights are close to 1 inside grains and close to 0 across grain
boundaries. The file also stores `tau`, `d_c`, `d_v` and `eta`, the values used to compute
the weights.

---

## Disk space

The size grows quickly: each clean map gives 5 maps in `dvp_data/` (`dvp00` plus one per halfwidth), and each
noisy map gives `--num_patches` patches plus the same number of alpha files. Check that
you have enough space before processing a large dataset.
