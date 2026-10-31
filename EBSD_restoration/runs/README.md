# runs

Trained model checkpoints. They are too large for GitHub (about 300 MB each), so they
are hosted on Google Drive:

**Download:** https://drive.google.com/drive/folders/1niMzP3rwMesRqFJRyeH6mnzvKwdW_sxB?usp=sharing

After downloading, place the `final/` and `sweep/` folders inside this `runs/` folder:

```
runs/
├── final/
│   └── l1_0.10_l2_0.03125_bf16/      # final model used in the paper
│       ├── best.pt
│       ├── last.pt
│       ├── metrics.json
│       └── DONE
└── sweep/                            # loss-ablation runs
    ├── l1_0_l2_1/
    ├── l1_0.00_l2_0.031250/
    └── l1_0.10_l2_0.031250/
```

To download from the command line instead:

```bash
pip install gdown
gdown --folder <link to Google Drive folder> -O runs
```

---

## Contents

| Run | λ1 (TV) | λ2 (missing) | Epochs | Data | Best val E_all (°) | Val E_miss (°) |
|---|---|---|---|---|---|---|
| `final/l1_0.10_l2_0.03125_bf16` | 0.10 | 0.03125 | 100 | full | 1.737 | 3.946 |
| `sweep/l1_0_l2_1` | 0 | 1 | 20 | 10 % | 2.772 | 5.097 |
| `sweep/l1_0.00_l2_0.031250` | 0 | 0.03125 | 20 | 10 % | 2.224 | 4.614 |
| `sweep/l1_0.10_l2_0.031250` | 0.10 | 0.03125 | 20 | 10 % | 2.137 | 4.494 |

Values are the validation errors logged during training (`metrics.json`). All runs use
seed 42, hexagonal symmetry and `dim = 48`. The final model was trained with
`ebsd_restormer/train.py`; the sweep runs with `ebsd_restormer/train_lambda_sweep.py`.

Each run folder contains:

- `best.pt`: checkpoint with the lowest validation error. **Use this one.**
- `last.pt`: checkpoint after the last epoch, used to resume training (`--resume`).
- `metrics.json`: training settings and best validation metrics.
- `DONE`: empty marker file written when training finished.

Both `.pt` files contain the model weights, the optimizer state and the training
arguments.

---

## Usage

Evaluate the final model on test data:

```bash
python eval_test.py \
    --test_root data_generator/data/patches/test_missing_blocks \
    --ckpt      runs/final/l1_0.10_l2_0.03125_bf16/best.pt
```

Rank the sweep runs:

```bash
python select_parameters/collect_sweep.py --root runs/sweep
```

