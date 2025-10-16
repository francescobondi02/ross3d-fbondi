#!/bin/bash

# ===============================
# Evaluation script for Multi3DRefer benchmark
# ===============================

export TOKENIZERS_PARALLELISM=false

# === INPUT ARGUMENTS ===
CKPT="$1"                # Path to model checkpoint
FRAME_STRATEGY="$2"      # e.g. uniform / mc_ratio95
MAX_FRAMES="$3"          # e.g. 10 / 32

# === DATA PATHS ===
DATA_ROOT="/cluster/project/cvg/data"
EMBODIEDSCAN_ROOT="/cluster/project/cvg/data/embodiedscan"

# === OUTPUT FILES ===
RESULTS_DIR="/cluster/home/fbondi/ross3d/results"
ANSWER_FILE="${RESULTS_DIR}/multi3drefer.jsonl"
OUTPUT_FILE="${RESULTS_DIR}/multi3drefer.csv"

# === PREPARATION ===
mkdir -p "$RESULTS_DIR"

echo "=============================="
echo " Evaluation for Multi3DRefer"
echo " Model checkpoint: $CKPT"
echo " Frame sampling:   $FRAME_STRATEGY"
echo " Max frames:       $MAX_FRAMES"
echo "=============================="

# --- INFERENCE ---
python3 ross3d/eval/model_multi3drefer.py \
    --model-path "$CKPT" \
    --video-folder "$DATA_ROOT" \
    --embodiedscan-folder "$EMBODIEDSCAN_ROOT" \
    --n_gpu 1 \
    --question-file /cluster/project/cvg/data/processed/multi3drefer_val_llava_style.json \
    --conv-mode qwen_1_5 \
    --answer-file "$ANSWER_FILE" \
    --frame_sampling_strategy "$FRAME_STRATEGY" \
    --max_frame_num "$MAX_FRAMES" \
    --overwrite_cfg true

# --- EVALUATION ---
if [ -f "$ANSWER_FILE" ]; then
    echo "Evaluating results and saving to $OUTPUT_FILE"
    python3 ross3d/eval/eval_multi3drefer.py \
        --input-file "$ANSWER_FILE" \
        --output-file "$OUTPUT_FILE"
else
    echo "[ERROR] Output file $ANSWER_FILE non trovato, inferenza fallita."
    exit 1
fi