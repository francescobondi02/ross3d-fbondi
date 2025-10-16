#!/usr/bin/env bash
#SBATCH --job-name=test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --output=test-%j.out
#SBATCH --error=test-%j.err

module purge
module load eth_proxy || true
module load stack/2024-06
module load cuda/12.1
module load gcc/12.2.0
module load openjdk/11.0.20.1_1

java --version

nvidia-smi
export PYTHONUNBUFFERED=1