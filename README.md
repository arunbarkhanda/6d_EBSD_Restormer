# EBSD Restoration with the 6D Restormer

This repository contains the code, trained model, and instructions for reproducing the results presented in our paper:

**Joint Denoising and Inpainting of Electron
Backscatter Diffraction Orientation Maps with a
Symmetry-Aware Loss**  
<authors>  
<journal, year>

We developed the 6D Restormer to restore Electron Backscatter Diffraction (EBSD) orientation maps of materials with hexagonal crystal symmetry. A single trained model can handle three types of corruption, individually or in combination:

- **Orientation noise:** perturbations in the measured orientations, modeled using the de la Vallée Poussin (DVP) distribution.
- **Misindexing:** pixels that have been assigned incorrect orientations.
- **Missing data:** unindexed pixels, missing blocks, strips, and other missing regions.

<p align="center">
  <img src="display_images/synthetic_clean.png" width="32%" alt="Clean synthetic EBSD map">
  <img src="display_images/synthetic_damaged.png" width="32%" alt="Damaged input map">
  <img src="display_images/synthetic_restored.png" width="32%" alt="Map restored by the 6D Restormer">
</p>
<p align="center">
  <em>Left: clean synthetic map. Middle: damaged input with 8° DVP orientation noise and a 20 × 20 missing block (white). Right: restored by the 6D Restormer. The black square marks the missing block. IPF-Z colouring.</em>
</p>

The model uses a continuous 6D rotation representation and a symmetry-aware loss function that accounts for crystallographically equivalent orientations.

You can use this repository to restore your own EBSD maps using our trained model, experiment with synthetic maps, or train a new model.
## Contents

- [Installation](#1-installation)
- [Download the trained model](#2-download-the-trained-model)
- [Restore your own EBSD maps](#3-restore-your-own-ebsd-maps)
- [Try the model on example maps](#4-try-the-model-on-example-maps)
- [Train your own model](#5-train-your-own-model)
- [Reproduce the results from the paper](#6-reproduce-the-results-from-the-paper)

---

## 1. Installation

First, clone this repository and install the required Python packages:

```bash
git clone https://github.com/arunbarkhanda/6d_EBSD_Restormer.git
cd 6d_EBSD_Restormer
pip install -r requirements.txt
```

Python 3.10 or newer is required.

You do not need a GPU to use the trained model. Restoration can be performed on a CPU on Linux, macOS, or Windows. However, we recommend using a GPU if you plan to train the model from scratch.

We trained our model on the NCSA Delta cluster using CUDA 12.9.

**Note:** All commands in this README should be run from the root directory of the repository (`6d_EBSD_Restormer/`).

---

## 2. Download the trained model

The trained model (approximately 300 MB) is available on [Google Drive](https://drive.google.com/drive/folders/1niMzP3rwMesRqFJRyeH6mnzvKwdW_sxB?usp=sharing).

Download the `final/` folder and place it inside the `runs/` directory.

Alternatively, you can download it directly from the terminal using `gdown`:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1niMzP3rwMesRqFJRyeH6mnzvKwdW_sxB?usp=sharing" -O runs
```

The checkpoint used to obtain the results reported in the paper is:

```text
runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```

For more information about the trained model, see [`runs/README.md`](runs/README.md).

---

## 3. Restore your own EBSD maps

If you are interested in using our model to restore your own EBSD maps, you only need to follow the steps in this section. There is no need to generate synthetic data or retrain the model.

The restoration pipeline supports `.ctf`, `.npy`, and `.npz` files.

We have included a measured titanium EBSD map used in the paper so that you can try the restoration pipeline before using it on your own data.

### Step 1: Prepare the input map

```bash
python restore_your_maps/make_model_input.py \
    restore_your_maps/input_maps/Ti_sample24_c11_256_by_256.ctf
```

This prepares the EBSD map in the input format required by the model.

### Step 2: Restore the map

```bash
python restore_your_maps/restore.py \
    --input restore_your_maps/model_input \
    --ckpt runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```

The restored EBSD map will be saved as:

```text
restore_your_maps/restored_maps/Ti_sample24_c11_256_by_256_restored.ctf
```

You can open the restored `.ctf` file in MTEX(Matlab).

To restore your own EBSD maps, place them in the `restore_your_maps/input_maps/` directory and run the same two steps using your input files or folder.

For more details on supported file formats, input preparation, and restoration options, see [`restore_your_maps/README.md`](restore_your_maps/README.md).

**Note:** The released model was trained on single-phase maps with hexagonal crystal symmetry and is intended only for such maps.

---

## 4. Try the model on example maps

We have included 10 clean synthetic EBSD maps in the repository:

```text
data_generator/clean_maps_generator/test0001.npy
...
data_generator/clean_maps_generator/test0010.npy
```

These maps allow you to experiment with different types of corruption and evaluate the restored maps against the corresponding clean maps.

In the following example, we add orientation noise and missing square blocks to the clean maps, restore them using the trained model, and compute the disorientation errors.

### Step 1: Add orientation noise

We use DVP noise with halfwidths of 2° and 8° in this example.

```bash
python data_generator/noise_generator/add_dvp_noise.py \
    --clean_dir data_generator/clean_maps_generator \
    --out_dir   data_generator/data/example/dvp \
    --halfwidths 2 8
```

You can change `--halfwidths` to experiment with different noise levels.

### Step 2: Introduce missing data

In this example, we introduce 20 missing square blocks of size 10 × 10 pixels in each map.

```bash
python data_generator/preprocess_test_data.py \
    --dvp_root  data_generator/data/example/dvp \
    --clean_dir data_generator/clean_maps_generator \
    --out_dir   data_generator/data/example/patches \
    --num_squares_range 20 20 \
    --square_width 10 \
    --mis_frac_range 0 0 \
    --unindexed_frac_range 0 0 \
    --boundary_frac_range 0 0 \
    --num_strips_range 0 0
```

You can modify these parameters to experiment with different types and amounts of missing data, including missing blocks, randomly missing pixels, missing pixels along grain boundaries, and strips.

### Step 3: Restore the maps and evaluate the results

```bash
python eval_test.py \
    --test_root data_generator/data/example/patches \
    --ckpt      runs/final/l1_0.10_l2_0.03125_bf16/best.pt \
    --out       data_generator/data/example/results.json
```

Since the corresponding clean maps are available, we can evaluate the accuracy of the restoration using the following three metrics:

| Metric | Description |
|---|---|
| `E_all` | Mean disorientation error over all pixels |
| `E_obs` | Mean disorientation error over observed pixels |
| `E_miss` | Mean disorientation error over missing pixels |

All errors are reported in degrees. The script reports the errors for each noise level, along with the error of the corrupted input on the observed pixels.

---

## 5. Train your own model

If you would like to train the 6D Restormer from scratch, this section describes how to prepare the training and validation datasets and train the model.

### Preparing the clean maps

You can either download the synthetic EBSD maps used in the paper or generate your own maps using DREAM.3D.

Instructions for downloading and generating the clean maps are available in [`data_generator/clean_maps_generator/README.md`](data_generator/clean_maps_generator/README.md).

Place the training and validation maps in the following directories:

```text
data_generator/data/clean_data/
├── training/
└── validation/
```

Each map should be saved as a `.npy` file with dimensions `H × W × 3`, containing Bunge Euler angles in radians.

The following data preparation steps are shown for the training dataset. **Repeat Steps 1–3 for the validation dataset by replacing `training` with `validation` in the corresponding paths.**

### Step 1: Add orientation noise

```bash
python data_generator/noise_generator/add_dvp_noise.py \
    --clean_dir data_generator/data/clean_data/training \
    --out_dir   data_generator/data/dvp_data/training \
    --halfwidths 0 2 4 8 12
```

We use DVP noise with halfwidths of 0°, 2°, 4°, 8°, and 12°. A halfwidth of 0° corresponds to the original noise-free map, which is saved in the `dvp00/` directory.

### Step 2: Generate training patches

The following script extracts patches from the maps and introduces additional corruptions, including misindexing and missing data.

```bash
python data_generator/preprocess_data.py \
    --dvp_root  data_generator/data/dvp_data/training \
    --clean_dir data_generator/data/clean_data/training \
    --out_dir   data_generator/data/patches/training \
    --num_patches 2 \
    --num_squares_range 0 10 \
    --num_strips_range 0 1 \
    --strip_width 10
```

You can modify the corruption parameters depending on the type of data you want to train the model on.

### Step 3: Precompute the edge weights

We precompute the edge weights (alpha) used in the loss function before training.

```bash
python data_generator/compute_alpha.py \
    --patches_root data_generator/data/patches/training \
    --out_root     data_generator/data/alpha/training
```

Make sure that the patches and corresponding edge weights have been generated for both the training and validation datasets before proceeding to the next step.

### Step 4: Train the model

The following command uses the selected loss weights, batch size, and number of epochs used in the paper.

```bash
python -m ebsd_restormer.train \
    --train_data     data_generator/data/patches/training \
    --val_data       data_generator/data/patches/validation \
    --use_precomputed_alpha \
    --alpha_root     data_generator/data/alpha/training \
    --val_alpha_root data_generator/data/alpha/validation \
    --lambda1 0.10 \
    --lambda2 0.03125 \
    --batch_size 16 \
    --epochs 100 \
    --amp \
    --out_dir runs/my_model
```

The best model checkpoint will be saved as:

```text
runs/my_model/best.pt
```

If training is interrupted, you can resume it by adding the following argument to the training command:

```bash
--resume runs/my_model/last.pt
```

Once training is complete, you can evaluate your model using the evaluation script described in Section 4, replacing the checkpoint path with the path to your newly trained model.

For more information about data generation, directory structure, corruption parameters, and test datasets, see:

- [`data_generator/README.md`](data_generator/README.md)
- [`data_generator/data/README.md`](data_generator/data/README.md)

---

## 6. Reproduce the results from the paper

We have included the Slurm scripts used for our experiments on the NCSA Delta cluster. These scripts cover data generation, hyperparameter selection, model training, loss ablation, and test-set evaluation.

If you are using a different computing cluster, you may need to modify the Slurm account, partition, and paths to the datasets and checkpoints.

Before submitting the jobs, create the directories for the log files:

```bash
mkdir -p logs train_logs
```

You can then submit the corresponding scripts using:

```bash
sbatch <script>
```

The following table summarizes the scripts used in our experiments.

| Experiment | Script | Output |
|---|---|---|
| DVP noise generation | `gen_dvp_noise.sh` | Noisy maps |
| Training patch generation | `gen_patches.sh` | Training and validation patches |
| Edge weight computation | `gen_alpha.sh` | Precomputed edge weights |
| Hyperparameter sweep (λ1 × λ2, seed 42) | `sweep_lambda.sh` | `runs/sweep/` |
| Retraining of the top four candidates with seeds 43–45 | `sweep_seeds_top4.sh` | `runs/seedsweep/` |
| Evaluation of the final hyperparameter candidates (Table 1) | `eval_sweep_finalists.sh` | `select_hyperparameters/sweep_finalists_E.csv` |
| Loss ablation study | `eval_loss_ablation.sh` | `select_hyperparameters/loss_ablation_E.csv` |
| Final model training (100 epochs) | `final_train_bf16.sh` | `runs/final/` |
| Test-set evaluation | `eval_test.sh` | `test_output/` |

The hyperparameter selection results reported in the paper are available in the `select_hyperparameters/` directory.

We have not included the individual checkpoints from the hyperparameter sweep. However, they can be regenerated using the provided scripts.

### Training history of the released model

For reproducibility, we would like to mention a small change that was made during the training of the released model.

We initially trained the model using an FP16 forward pass for epochs 0–5. During epoch 6, we encountered a numerical overflow. We therefore resumed training from the epoch-5 checkpoint using BF16 for the forward pass and FP32 for the loss computation.

The remaining epochs (6–99) were trained using `final_train_bf16.sh`, without restarting the learning-rate schedule.

If you run `final_train_bf16.sh` from scratch, all 100 epochs will be trained using BF16 for the forward pass. This differs slightly from the training history of the released checkpoint.

---

## Repository structure

The repository is organized as follows:

```text
6d_EBSD_Restormer/
├── ebsd_restormer/
│   ├── restormer_arch.py       # 6D Restormer architecture
│   ├── losses.py               # Symmetry-aware three-term loss
│   ├── train.py                # Model training
│   └── train_lambda_sweep.py   # Hyperparameter sweep
│
├── basic_scripts/              # Orientation conversions and symmetry operations
├── data_generator/             # Clean maps, noise, and patch generation
├── restore_your_maps/          # Restoration of measured EBSD maps
├── select_hyperparameters/     # Hyperparameter selection scripts and results
├── runs/                       # Trained model and checkpoints
├── eval_test.py                # Test-set evaluation
├── requirements.txt            # Python dependencies
└── *.sh                        # Slurm scripts used on NCSA Delta
```

Additional README files are provided in the corresponding directories for more detailed instructions.

---

## Citation

If you use our code, trained model, or synthetic dataset in your research, please cite our paper:

```bibtex
<BibTeX of the paper>
```

If you use the synthetic EBSD dataset, please also cite:

Barkhanda, A., & Athavale, P. (2026). Synthetic EBSD Orientation Maps for Joint Denoising and Inpainting (Version 1.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24772130

---

## License

This repository is released under the GNU Affero General Public License v3.0 (AGPL-3.0). See [`LICENSE`](LICENSE) for details.

`ebsd_restormer/restormer_arch.py` is adapted from the official [Restormer](https://github.com/swz30/Restormer) implementation (Zamir et al., CVPR 2022), which is distributed under the MIT License. A copy of its license is available in [`ebsd_restormer/LICENSE.restormer.md`](ebsd_restormer/LICENSE.restormer.md).
