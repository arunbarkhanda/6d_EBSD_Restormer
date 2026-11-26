#!/bin/bash
#SBATCH --job-name=ebsd-eval-test
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_test_%j.out
#SBATCH --error=logs/eval_test__%j.err

set -euo pipefail
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"

# ---- EDIT THESE TWO PATHS ----
TEST_ROOT=/work/nvme/bihw/abarkhanda/data/patches/test_missing_blocks
CKPT=/work/nvme/bihw/abarkhanda/runs/final/l1_0.10_l2_0.03125_bf16/best.pt
# ------------------------------

echo "Started: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader

mkdir -p test_output

python -u eval_test.py \
    --test_root "$TEST_ROOT" \
    --ckpt "$CKPT" \
    --tile 128 --overlap 64 \
    --out "test_output/$(basename "$TEST_ROOT")_${SLURM_JOB_ID}.json"

echo "Finished: $(date)"
