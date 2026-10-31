#!/bin/bash
# ------------------------------------------------------------------------------
# E_all / E_obs / E_miss for the loss-ablation table (seed 42, same 10% val
# subset and same script as eval_E.sh):
#   (lambda1, lambda2) = (0, 1), (0, 0.03125), (0.1, 0.03125)
# Writes deg_obs_E_ablation.csv.  Submit from the repo root:  sbatch eval_E_ablation.sh
# ------------------------------------------------------------------------------
#SBATCH --job-name=ebsd-eval-E-abl
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=verbose,per_task:1
#SBATCH --time=00:45:00
#SBATCH --output=train_logs/eval_E_abl_%j.out
#SBATCH --error=train_logs/eval_E_abl_%j.err

set -euo pipefail
module reset
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"
mkdir -p train_logs

DIRS=(
  runs/sweep/l1_0_l2_1
  runs/sweep/l1_0.00_l2_0.031250
  runs/sweep/l1_0.1_l2_0.03125
)
for d in "${DIRS[@]}"; do [ -f "$d/best.pt" ] || echo "WARNING: missing $d/best.pt"; done

python select_parameters/eval_misorientation.py "${DIRS[@]}" \
    --amp --out deg_obs_E_ablation.csv
echo "Done ($(date))"
