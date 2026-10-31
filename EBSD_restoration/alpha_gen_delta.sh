#!/bin/bash
#SBATCH --job-name=ebsd-alpha-train
#SBATCH --account=bihw-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=24:00:00
#SBATCH --output=logs/alpha_train_%j.out
#SBATCH --error=logs/alpha_train_%j.err

set -euo pipefail

module load miniforge3-python
source ~/ebsd-env/bin/activate

cd "$SLURM_SUBMIT_DIR"

echo "=== Alpha precompute: training ==="
echo "Started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

python data_generator/compute_alpha.py \
    --patches_root /work/nvme/bihw/abarkhanda/data/patches/training_data \
    --out_root /work/nvme/bihw/abarkhanda/data/alpha/training_data \
    --eta 0.1 \
    --symmetry hex \
    --workers "${SLURM_CPUS_PER_TASK}"
# python data_generator/compute_alpha.py \
#     --patches_root /work/nvme/bihw/abarkhanda/data/patches/validation_data \
#     --out_root /work/nvme/bihw/abarkhanda/data/alpha/validation_data \
#     --eta 0.1 \
#     --symmetry hex \
#     --workers "${SLURM_CPUS_PER_TASK}"

echo "Finished: $(date)"