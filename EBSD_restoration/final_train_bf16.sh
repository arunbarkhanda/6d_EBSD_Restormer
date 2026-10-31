#!/bin/bash
# Final EBSD Restormer training — exact lambda-sweep regime, scaled up.
#   sweep regime: lr 3e-4, cosine, NO warmup, grad_clip 1.0, wd 1e-4,
#                 min_lr_ratio 0.01, batch 16, dim 48, bf16 forward + fp32 loss + compile + fast
#   differences from sweep (intended): 100 epochs, 100% train+val data
#   config: lambda_reg=0.10, lambda_miss=0.03125, seed 42
#   Auto-resume chaining: submit ONCE.
#SBATCH --job-name=ebsd-final
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=48:00:00
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=verbose,per_task:1
#SBATCH --output=train_logs/final_%j.out
#SBATCH --error=train_logs/final_%j.err

set -euo pipefail
module reset
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"
mkdir -p train_logs

DATA=/work/nvme/bihw/abarkhanda/data
OUT="/work/nvme/bihw/abarkhanda/runs/final/l1_0.10_l2_0.03125_bf16"   # bf16 forward + fp32 loss; seeded from epoch-5 best.pt
mkdir -p "$OUT"

SEG=${SEG:-1} ; MAX_SEG=8
if [ -f "$OUT/DONE" ]; then echo "[done] already complete"; exit 0; fi
if [ "$SEG" -lt "$MAX_SEG" ]; then
  if sbatch --dependency=afterany:"$SLURM_JOB_ID" --export=ALL,SEG=$((SEG+1)) final_train_bf16.sh; then
    echo "[chain] queued segment $((SEG+1)) of $MAX_SEG (after $SLURM_JOB_ID)"
  else echo "[chain] WARNING: could not queue next segment"; fi
fi

RESUME=""
if [ -f "$OUT/last.pt" ]; then RESUME="--resume $OUT/last.pt"; echo "[resume] $OUT/last.pt"
else echo "[start] from scratch"; fi

echo "FINAL  seg=$SEG  OUT=$OUT  ($(date))"

python -u -m ebsd_restormer.train \
    --train_data     "$DATA/patches/training_data" \
    --val_data       "$DATA/patches/validation_data" \
    --use_precomputed_alpha \
    --alpha_root     "$DATA/alpha/training_data" \
    --val_alpha_root "$DATA/alpha/validation_data" \
    --out_dir        "$OUT" \
    --device         cuda \
    --epochs         100 \
    --batch_size     16 \
    --num_workers    16 \
    --dim            48 \
    --lambda1        0.10 \
    --lambda2        0.03125 \
    --lr             3e-4 \
    --warmup_epochs  0 \
    --min_lr_ratio   0.01 \
    --weight_decay   1e-4 \
    --grad_clip      1.0 \
    --seed           42 \
    --amp --compile --fast \
    $RESUME

touch "$OUT/DONE"
echo "[done] $OUT  ($(date))"