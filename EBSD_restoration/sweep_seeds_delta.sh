#!/bin/bash
#SBATCH --job-name=ebsd-seedsweep
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=10:00:00
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=verbose,per_task:1
#SBATCH --output=train_logs/seedsweep_%A_%a.out
#SBATCH --error=train_logs/seedsweep_%A_%a.err
#SBATCH --array=0-11%12                 # 4 candidates x 3 seeds = 12 tasks; 8 concurrent

set -euo pipefail
module reset
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"
# mkdir -p train_logs runs/seedsweep

# --- top-4 candidates (edit to match YOUR selection) -------------------------
CANDS=(
  "0.05 0.015625"   # best deg_all (2.121)
  "0.05 0.03125"    # best deg_miss (4.457), strong all-round
  "0.1  0.03125"    # deg_all 2.123
  "0.15 0.03125"    # deg_all 2.136
)
# --- three seeds -------------------------------------------------------------
SEEDS=(43 44 45)

# --- map array index -> (candidate, seed) ------------------------------------
NC=${#CANDS[@]}                                   # 4
CI=$(( SLURM_ARRAY_TASK_ID % NC ))               # 0..3  -> which candidate
SI=$(( SLURM_ARRAY_TASK_ID / NC ))               # 0..2  -> which seed
read L1 L2 <<< "${CANDS[$CI]}"
SEED="${SEEDS[$SI]}"

EPOCHS=20; SUBSET=0.1; VAL_SUBSET=0.1
DATA=/work/nvme/bihw/abarkhanda/data
OUT="runs/seedsweep/l1_${L1}_l2_${L2}_s${SEED}"   # <-- seed in the path!
echo "CONFIG task=$SLURM_ARRAY_TASK_ID lambda1=$L1 lambda2=$L2 seed=$SEED out=$OUT  ($(date))"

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
    --subset_seed 42 \
    --seed "$SEED" \
    --amp --compile --fast \
    $RESUME

touch "$OUT/DONE"
echo "[done] $OUT  ($(date))"