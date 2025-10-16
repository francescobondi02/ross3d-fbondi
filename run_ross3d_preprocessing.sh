#!/usr/bin/env bash
#
#SBATCH --job-name=ross3d-preproc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=ross3d-preproc-%j.out
#SBATCH --error=ross3d-preproc-%j.err

### === Moduli (no modulo python se usi conda) ===
module purge
module load eth_proxy || true
# module load python/3.11.6_cuda   # SCONSIGLIATO se attivi conda

### === Conda ===
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ross3d

# >>> Evita oversubscription di thread interni <<<
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Lancia in parallelo usando tutti i core allocati
python scripts/3d/preprocessing/generate_image_scannet_opt.py --fast

# Extract point clouds
python scripts/3d/preprocessing/extract_scannet_pcd_opt.py
