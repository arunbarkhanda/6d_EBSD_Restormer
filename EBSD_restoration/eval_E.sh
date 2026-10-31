#!/bin/bash
# ------------------------------------------------------------------------------
# Compute the professor's metric E_all / E_obs / E_miss (exact pixel-pooled
# misorientation over all / observed / missing pixels) for the four finalist
# configs across all four seeds (42 + 43/44/45), on the seed-42 10% val subset.
# Uses the NEW eval script (also prints deg_* for cross-check).
# Writes deg_obs_E.csv.  Submit from the repo root:  sbatch eval_E.sh
# ------------------------------------------------------------------------------
#SBATCH --job-name=ebsd-eval-E
#SBATCH --account=bihw-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --gpus-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --gpu-bind=verbose,per_task:1
#SBATCH --time=01:30:00
#SBATCH --output=train_logs/eval_E_%j.out
#SBATCH --error=train_logs/eval_E_%j.err

set -euo pipefail
module reset
module load miniforge3-python
source ~/ebsd-env/bin/activate
cd "$SLURM_SUBMIT_DIR"
mkdir -p train_logs

# seed 42 lives in runs/sweep; seeds 43/44/45 in runs/seedsweep
SEED42_DIRS=(
  runs/sweep/l1_0.05_l2_0.015625
  runs/sweep/l1_0.05_l2_0.031250
  runs/sweep/l1_0.1_l2_0.03125
  runs/sweep/l1_0.15_l2_0.031250
)

echo "Computing E_all/E_obs/E_miss for the 4 finalists x 4 seeds ($(date))"
python select_parameters/eval_misorientation.py \
    runs/seedsweep/* \
    "${SEED42_DIRS[@]}" \
    --amp --out deg_obs_E.csv
echo "Done ($(date))"
