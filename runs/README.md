# runs

Trained model checkpoint. It is too large for GitHub (about 300 MB), so it is hosted on
Google Drive:

**Download:** https://drive.google.com/drive/folders/1niMzP3rwMesRqFJRyeH6mnzvKwdW_sxB?usp=sharing

After downloading, place the `final/` folder inside this `runs/` folder:

```
runs/
└── final/
    └── l1_0.10_l2_0.03125_bf16/      # final model used in the paper
        ├── best.pt
        ├── last.pt
        ├── metrics.json
        └── DONE
```

To download from the command line instead:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1niMzP3rwMesRqFJRyeH6mnzvKwdW_sxB?usp=sharing" -O runs/final
```

---

## Contents

| Run | λ1 (TV) | λ2 (missing) | Epochs | Data |
|---|---|---|---|---|
| `final/l1_0.10_l2_0.03125_bf16` | 0.10 | 0.03125 | 100 | full |

The run uses seed 42, hexagonal symmetry and `dim = 48`, and was trained with `ebsd_restormer/train.py`.

The run folder contains:

- `best.pt`: checkpoint with the lowest validation loss. **Use this one.**
- `last.pt`: checkpoint after the last epoch, used to resume training (`--resume`).
- `metrics.json`: training settings and best validation metrics.
- `DONE`: empty marker file written when training finished.

Both `.pt` files contain the model weights, the optimizer state and the training
arguments.

The loss-ablation runs from the hyperparameter sweep are not provided as checkpoints.
They can be retrained with `sweep_lambda.sh` (`ebsd_restormer/train_lambda_sweep.py`);
their results are in `select_hyperparameters/`.

---

## Usage

Evaluate the final model on test data:

```bash
python eval_test.py \
    --test_root data_generator/data/patches/test_missing_blocks \
    --ckpt      runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```
