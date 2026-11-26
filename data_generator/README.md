# Data Generator

This pipeline converts clean EBSD maps into (clean, noisy, mask) training patches through three preprocessing stages, each performed once before training.

```
clean maps  ──►  + DVP noise  ──►  + misindexing & missing data, cut into patches
(.npy)           (dvpXX/*.npy)      (patches/dvpXX/*.npz)
```

Maps are `(H, W, 3)` Bunge ZXZ Euler angles in radians, dtype
`float32`. Missing pixels are stored as `(0, 0, 0)`. Mask convention is
`1 = missing`, everywhere.

Run every command below **from the repository root** (`6d_EBSD_Restormer/`).

---

## Step 1 — Get the clean maps

The clean maps are the ground truth for every later stage. You can either download
the pre-generated set or make your own with DREAM.3D.

### Option A — Download the pre-generated maps (recommended)

If you just want to run the pipeline, download the pre-generated clean hexagonal
maps instead of installing DREAM.3D.

**Download Link:** https://drive.google.com/drive/folders/1NzL_b9_CkXRQ0NPT7uGsqw4-hmKVP_GF?usp=sharing

or Use the commands below:

```bash
pip install gdown

# download the entire Drive folder into data_generator/data/clean_data/
gdown --folder "https://drive.google.com/drive/folders/1NzL_b9_CkXRQ0NPT7uGsqw4-hmKVP_GF?usp=sharing" -O data_generator/data/clean_data
```

Then unzip the archives into the matching split folders:

```bash
unzip data_generator/data/clean_data/training_data.zip   -d data_generator/data/clean_data/training/
unzip data_generator/data/clean_data/validation_data.zip -d data_generator/data/clean_data/validation/
unzip data_generator/data/clean_data/test_data.zip       -d data_generator/data/clean_data/testing/
```

The `.npy` clean maps now sit under `data_generator/data/clean_data/`, ready for Step 2.

### Option B — Generate them yourself

Generating new maps requires [DREAM.3D](http://dream3d.bluequartz.net/Download/). See
**[`clean_maps_generator/README.md`](clean_maps_generator/README.md)** for the full
procedure (installing DREAM.3D, editing the paths in `generate_synthetic_maps.py`,
choosing output names, and changing the microstructure statistics).

Ten example maps (`benchmark001.npy … benchmark010.npy`, 256×256×3) ship in the
repo under `data_generator/clean_maps_generator/`.

---

## Step 2 — Add DVP noise

Apply de la Vallée Poussin orientation noise to every clean map at one or more
halfwidths (in degrees). Each halfwidth is written to its own subfolder
(`dvp02/ dvp04/ dvp08/ dvp12/ …`). A noise-free level `dvp00/` (a copy of the clean
maps) is also used, so that the training data includes patches with clean orientations.

Run this once per split (`training/`, `validation/`, `testing/`); the training split
is shown here.

```bash
python data_generator/noise_generator/add_dvp_noise.py \
    --clean_dir data_generator/data/clean_data/training \
    --out_dir   data_generator/data/dvp_data/training \
    --halfwidths 2 4 8 12 \
    --seed 42

# noise-free level dvp00: a copy of the clean maps
mkdir -p data_generator/data/dvp_data/training/dvp00
cp -r data_generator/data/clean_data/training/* data_generator/data/dvp_data/training/dvp00/
```

This stage adds **only** the DVP orientation noise. Misindexing and missing-data
corruptions are applied in Step 3.

---

## Step 3 — Build training patches

Load each DVP-noisy map and its matching clean map and cut random patches from the same locations. Each patch is then corrupted independently with randomly sampled levels of misindexing and missing data (grain-boundary dropouts, random unindexed pixels, squares and strips, applied in that order). Sampling the levels per patch gives the model a full spread from near-clean to heavily corrupted.

Like Step 2, run this once per split. The training split is shown here.

```bash
python data_generator/preprocess_data.py \
    --dvp_root  data_generator/data/dvp_data/training \
    --clean_dir data_generator/data/clean_data/training \
    --out_dir   data_generator/data/patches/training \
    --num_patches 2 \
    --patch_size  128 \
    --mis_frac_range       0.0 0.20 \
    --unindexed_frac_range 0.0 0.20 \
    --boundary_frac_range  0.0 0.20 \
    --num_squares_range 0 10 --square_width 15 \
    --num_strips_range  0 1  --strip_width  10
```

Each corruption level is drawn per patch from a `[MIN, MAX]` range (a range of
`0.0 0.0` disables that corruption). Key flags:

| Flag | Default | Used in paper | Meaning |
|------|---------|---------------|---------|
| `--dvp_root` | (required) | (required) | root of the `dvpXX/` folders from Step 2 |
| `--clean_dir` | (required) | (required) | folder of clean maps (targets) |
| `--out_dir` | (required) | (required) | root for the output `dvpXX/*.npz` patches |
| `--halfwidths` | all found | all found | restrict to specific DVP halfwidths |
| `--num_patches` | 4 | 2 | random patches cut per map |
| `--patch_size` | 128 | 128 | patch side length (pixels) |
| `--seed` | 42 | 42 | base RNG seed (sub-seeded per folder & map) |
| `--mis_frac_range` | 0.0 0.20 | 0.0 0.20 | fraction of misindexed pixels |
| `--unindexed_frac_range` | 0.0 0.20 | 0.0 0.20 | fraction of random unindexed pixels |
| `--boundary_frac_range` | 0.0 0.20 | 0.0 0.20 | fraction of grain-boundary dropouts |
| `--boundary_angle_deg` | 5.0 | 5.0 | misorientation threshold for a boundary |
| `--num_squares_range` | 0 20 | 0 10 | count of square dropouts |
| `--square_width` | 15 | 15 | square dropout side (pixels) |
| `--num_strips_range` | 0 0 | 0 1 | count of missing strips |
| `--strip_width` | 5 | 10 | strip width (pixels) |

Each output `.npz` holds `clean (P,P,3)` and `noisy (P,P,3)` (both Euler) plus
`mask (P,P)` (`1 = missing`). The resulting `data_generator/data/patches/training` folder is
passed to training via `--train_data`, and `data_generator/data/patches/validation` via `--val_data`;
see the repo root `README.md` for step 4.

