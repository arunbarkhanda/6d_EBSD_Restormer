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
#SBATCH --output=logs/eval_test_missing_blocks_%j.out
#SBATCH --error=logs/eval_test_missing_blocks_%j.err

set -euo pipefail
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"

# ---- EDIT THESE TWO PATHS ----
# TEST_ROOT=/work/nvme/bihw/abarkhanda/data/patches/test_data
TEST_ROOT=/work/nvme/bihw/abarkhanda/data/dvp_data/test_data
CKPT=/work/nvme/bihw/abarkhanda/runs/final/l1_0.10_l2_0.03125_bf16/best.pt
# ------------------------------

echo "Started: $(date)  Node: $(hostname)"
nvidia-smi --query-gpu=name --format=csv,noheader

# python -u eval_test.py \
#     --test_root "$TEST_ROOT" \
#     --ckpt "$CKPT" \
#     --tile 128 --overlap 64 \
#     --out "test_phase/test_summary_${SLURM_JOB_ID}.json"

# python -u eval_test.py \
#     --test_root /work/nvme/bihw/abarkhanda/data/dvp_data/test_data \
#     --clean_root /work/nvme/bihw/abarkhanda/data/clean_maps/test_data \
#     --ckpt "$CKPT" \
#     --tile 128 --overlap 64 \
#     --out "test_phase/test_summary_dvponly_${SLURM_JOB_ID}.json"

# python -u eval_test.py \
#     --test_root /work/nvme/bihw/abarkhanda/data/patches/test_missing_dispersed \
#     --ckpt "$CKPT" \
#     --tile 128 --overlap 64 \
#     --out "test_phase/test_summary_missing_dispersed_${SLURM_JOB_ID}.json"

python -u eval_test.py \
    --test_root /work/nvme/bihw/abarkhanda/data/patches/test_missing_blocks \
    --ckpt "$CKPT" \
    --tile 128 --overlap 64 \
    --out "test_phase/test_summary_missing_blocks_${SLURM_JOB_ID}.json"

echo "Finished: $(date)"
