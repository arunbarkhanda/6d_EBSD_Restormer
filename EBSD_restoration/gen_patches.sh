#!/bin/bash
#SBATCH --job-name=ebsd-patches-test
#SBATCH --account=bihw-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=24:00:00
#SBATCH --output=logs/patches_test_missing_blocks_%j.out
#SBATCH --error=logs/patches_test_missing_blocks_%j.err

set -euo pipefail

# Load Python and activate environment
module load miniforge3-python
source ~/ebsd-env/bin/activate

cd "$SLURM_SUBMIT_DIR"

echo "=== Patch generation: training ==="
echo "Started: $(date)"
echo "Node: $(hostname)"
echo "Python: $(which python)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

# python data_generator/preprocess_data.py \
#     --dvp_root /work/nvme/bihw/abarkhanda/data/dvp_data/training_data \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/training_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/patches/training_data \
#     --num_patches 2 \
#     --patch_size 128 \
#     --seed 42 \
#     --mis_frac_range 0.0 0.20 \
#     --unindexed_frac_range 0.0 0.20 \
#     --boundary_frac_range 0.0 0.20 \
#     --num_squares_range 0 10 \
#     --square_width 15 \
#     --num_strips_range 0 1 \
#     --strip_width 10 \
#     --workers "${SLURM_CPUS_PER_TASK}"

# python data_generator/preprocess_data.py \
#     --dvp_root /work/nvme/bihw/abarkhanda/data/dvp_data/validation_data \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/validation_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/patches/validation_data \
#     --num_patches 2 \
#     --patch_size 128 \
#     --seed 42 \
#     --mis_frac_range 0.0 0.20 \
#     --unindexed_frac_range 0.0 0.20 \
#     --boundary_frac_range 0.0 0.20 \
#     --num_squares_range 0 10 \
#     --square_width 15 \
#     --num_strips_range 0 1 \
#     --strip_width 10 \
#     --workers "${SLURM_CPUS_PER_TASK}"

# python data_generator/preprocess_data.py \
#     --dvp_root /work/nvme/bihw/abarkhanda/data/dvp_data/test_data \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/test_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/patches/test_data \
#     --num_patches 1 \
#     --patch_size 256 \
#     --seed 42 \
#     --mis_frac_range 0.0 0.20 \
#     --unindexed_frac_range 0.0 0.20 \
#     --boundary_frac_range 0.0 0.20 \
#     --num_squares_range 0 20 \
#     --square_width 15 \
#     --num_strips_range 0 2 \
#     --strip_width 10 \
#     --workers "${SLURM_CPUS_PER_TASK}"

# python data_generator/preprocess_test_data.py \
#     --dvp_root /work/nvme/bihw/abarkhanda/data/dvp_data/test_data \
#     --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/test_data \
#     --out_dir /work/nvme/bihw/abarkhanda/data/patches/test_missing_dispersed \
#     --num_patches 1 \
#     --patch_size 256 \
#     --seed 42 \
#     --mis_frac_range 0.0 0.0 \
#     --unindexed_frac_range 0.10 0.10 \
#     --boundary_frac_range 0.0 0.0 \
#     --num_squares_range 0 0 \
#     --square_width 0 \
#     --num_strips_range 0 0 \
#     --strip_width 0 \
#     --workers "${SLURM_CPUS_PER_TASK}"

python data_generator/preprocess_test_data.py \
    --dvp_root /work/nvme/bihw/abarkhanda/data/dvp_data/test_data \
    --clean_dir /work/nvme/bihw/abarkhanda/data/clean_maps/test_data \
    --out_dir /work/nvme/bihw/abarkhanda/data/patches/test_missing_blocks \
    --num_patches 1 \
    --patch_size 256 \
    --seed 42 \
    --mis_frac_range 0.0 0.0 \
    --unindexed_frac_range 0.0 0.0 \
    --boundary_frac_range 0.0 0.0 \
    --num_squares_range 20 20 \
    --square_width 10 \
    --num_strips_range 0 0 \
    --strip_width 0 \
    --workers "${SLURM_CPUS_PER_TASK}"

echo "Finished: $(date)"