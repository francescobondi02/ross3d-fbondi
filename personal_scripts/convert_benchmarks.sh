#!/usr/bin/env bash
#
#SBATCH --job-name=convert_benchmarks
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=convert_benchmarks-%j.out
#SBATCH --error=convert_benchmarks-%j.err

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

cd /cluster/home/fbondi/ross3d
# Lancia in parallelo usando tutti i core allocati
python scripts/3d/preprocessing/process_sqa3d.py --sqa3d_dir /cluster/project/cvg/students/fbondi/benchmarks/sqa_task --output_dir /cluster/project/cvg