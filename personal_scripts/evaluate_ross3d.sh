#!/usr/bin/env bash
#SBATCH --job-name=ross3d-infer-all
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=nvidia_geforce_rtx_2080_ti:1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=08:00:00
#SBATCH --output=ross3d-infer-all-%j.out
#SBATCH --error=ross3d-infer-all-%j.err

module purge
module load eth_proxy || true
module load stack/2024-06
module load cuda/12.1
module load gcc/12.2.0
module load openjdk/11.0.20.1_1

java --version

nvidia-smi
export PYTHONUNBUFFERED=1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ross3d

# Provo a usare A100, quindi uso FA-2
#pip install "flash-attn>=2" --no-build-isolation

# No FA2
export HF_USE_FLASH_ATTENTION_2=0

# Evita oversubscription
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Cache Hugging Face fuori da HOME
export HF_HOME=/cluster/project/cvg/students/fbondi/checkpoints/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
mkdir -p "$HF_HOME" "$TRANSFORMERS_CACHE" "$HUGGINGFACE_HUB_CACHE"

# Dati
export SCANNET_ROOT=/cluster/project/cvg/data/scannet
# (se hai scaricato BEV precomputati, punta la variabile che lo script si aspetta)
# export BEV_ROOT=/cluster/project/cvg/data/bev  # opzionale

cd /cluster/home/fbondi/ross3d
# num_frames=32 è un buon compromesso
bash scripts/3d/eval/eval_all.sh \
    /cluster/project/cvg/students/fbondi/checkpoints/llava-video-qwen2-7b-ross3d \
    32