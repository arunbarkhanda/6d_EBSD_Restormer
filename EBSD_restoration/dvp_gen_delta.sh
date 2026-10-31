#!/bin/bash
#SBATCH --job-name=ebsd-dvp-train
#SBATCH --account=bihw-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32g
#SBATCH --time=24:00:00
#SBATCH --output=logs/dvp_test_%j.out
#SBATCH --error=logs/dvp_test_%j.err


set -euo pipefail

# Load Python and activate environment
module load miniforge3-python
source ~/ebsd-env/bin/activate

# echo "=== DVP noise generation: validation ==="
echo "=== DVP noise generation: training ==="

echo "Started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

# python data_generator/noise_generator/add_dvp_noise.py \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/training_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/dvp_data/training_data \
#     --halfwidths 2 4 8 12 \
#     --seed 42 \
#     --workers "${SLURM_CPUS_PER_TASK}"

# python data_generator/noise_generator/add_dvp_noise.py \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/validation_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/dvp_data/validation_data \
#     --halfwidths 2 4 8 12 \
#     --seed 42 \
#     --workers "${SLURM_CPUS_PER_TASK}"

python data_generator/noise_generator/add_dvp_noise.py \
    --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/test_data \
    --out_dir /work/nvme/bihw/abarkhanda/data/dvp_data/test_data \
    --halfwidths 2 4 8 12 \
    --seed 42 \
    --workers "${SLURM_CPUS_PER_TASK}"

echo "Finished: $(date)"