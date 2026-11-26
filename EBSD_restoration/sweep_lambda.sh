#!/bin/bash
# ------------------------------------------------------------------------------
# PARALLEL lambda1 x lambda2 sweep as a Slurm ARRAY -- one GPU PER pair, several
# pairs running at once. 16 pairs total; %N in --array controls how many run
# concurrently (raise if your allocation allows more GPUs, lower to be polite).
#   %4  -> 4 at a time -> ~4 waves  (~22h)
#   %8  -> 8 at a time -> ~2 waves  (~11h)
#   %16 -> all at once -> ~1 wave   (~5.5h, needs 16 GPUs free to you)
# Each task writes runs/sweep/<cfg>/ (own last.pt + DONE); resumable if killed.
# After the whole array finishes:  python select_hyperparameters/collect_sweep.py --root runs/sweep
# ------------------------------------------------------------------------------
#SBATCH --job-name=ebsd-sweep
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=10:00:00                 # per PAIR (runtime ~5.5h); well under 48h
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=verbose,per_task:1
#SBATCH --output=train_logs/sweep_%A_%a.out
#SBATCH --error=train_logs/sweep_%A_%a.err
#SBATCH --array=0-12%13                   # 16 pairs; 4 concurrent (edit %N as needed)

set -euo pipefail
module reset
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"
mkdir -p train_logs runs/sweep

# 16 pairs, index = SLURM_ARRAY_TASK_ID  (l1 in {0,1e-3,1e-2,1e-1} x l2 in {0.5,1,2,5})
# PAIRS=(
#   "0    0.5" "0    1" "0    2" "0    4"
#   "1e-3 0.5" "1e-3 1" "1e-3 2" "1e-3 4"
#   "1e-2 0.5" "1e-2 1" "1e-2 2" "1e-2 4"
#   "1e-1 0.5" "1e-1 1" "1e-1 2" "1e-1 4"
# )

# PAIRS=(
#   "0.2 0.5"
#   "0.5 0.5"
#   "0.1 0.25"
#   "0.2 0.25"
# )

# PAIRS=(
#   "0.2 0.125"
#   "0.3 0.125"
#   "0.5 0.125"
#   "0.3 0.25"
#   "0.5 0.25"
#   "0.7 0.25"
#   "0.7 0.5"
#   "1.0 0.5"
# )

# PAIRS=(
#   "0.2 0.0625"
#   "0.3 0.0625"
#   "0.4 0.0625"
#   "0.5 0.0625"
# )

# PAIRS=(
#   "0.1 0.03125"
#   "0.2 0.03125"
#   "0.3 0.03125"
#   "0.4 0.03125"
# )

# PAIRS=(
#   "0.05 0.03125"
#   "0.1  0.015625"
#   "0.05 0.015625"
#   "0.15 0.03125"
# )

# PAIRS=(
#   "0.00 0.000000"
#   "0.00 0.015625"
#   "0.00 0.031250"
#   "0.00 0.062500"

#   "0.05 0.015625"
#   "0.05 0.031250"
#   "0.05 0.062500"
#   "0.05 0.125000"

#   "0.10 0.015625"
#   "0.10 0.031250"
#   "0.10 0.062500"
#   "0.10 0.125000"

#   "0.15 0.015625"
#   "0.15 0.031250"
#   "0.15 0.062500"
#   "0.15 0.125000"
# )

PAIRS=(
  "0.02 0.00390625" "0.02 0.0078125" "0.02 0.015625" "0.02 0.03125" "0.02 0.0625" "0.02 0.125"
  "0.05 0.00390625" "0.05 0.0078125"
  "0.1  0.00390625" "0.1  0.0078125"
  "0.2  0.00390625" "0.2  0.0078125" "0.2 0.015625"
)

read L1 L2 <<< "${PAIRS[$SLURM_ARRAY_TASK_ID]}"

EPOCHS=20; SUBSET=0.1; VAL_SUBSET=0.1; SEED=42
DATA=/work/nvme/bihw/abarkhanda/data
OUT="runs/sweep/l1_${L1}_l2_${L2}"
echo "CONFIG task=$SLURM_ARRAY_TASK_ID lambda1=$L1 lambda2=$L2 out=$OUT  ($(date))"

if [ -f "$OUT/DONE" ]; then echo "[skip] $OUT already complete"; exit 0; fi
RESUME=""
[ -f "$OUT/last.pt" ] && RESUME="--resume $OUT/last.pt" && echo "[resume] $OUT"

python -u -m ebsd_restormer.train_lambda_sweep \
    --train_data     "$DATA/patches/training_data" \
    --val_data       "$DATA/patches/validation_data" \
    --use_precomputed_alpha \
    --alpha_root     "$DATA/alpha/training_data" \
    --val_alpha_root "$DATA/alpha/validation_data" \
    --out_dir     "$OUT" \
    --device      cuda \
    --epochs      "$EPOCHS" \
    --batch_size  16 \
    --num_workers 16 \
    --dim         48 \
    --lambda1     "$L1" \
    --lambda2     "$L2" \
    --subset_frac "$SUBSET" \
    --val_subset_frac "$VAL_SUBSET" \
    --subset_seed "$SEED" \
    --seed "$SEED" \
    --amp --compile --fast \
    $RESUME

touch "$OUT/DONE"
echo "[done] $OUT  ($(date))"
