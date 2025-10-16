#!/bin/bash

export TOKENIZERS_PARALLELISM=false

CKPT="$1"
#ANWSER_FILE="results/$1/sqa3d.jsonl"
#OUTPUT_FILE="results/$1/sqa3d.csv"

# Added by me, changed
DATA_ROOT="/cluster/project/cvg/data"
EMBODIEDSCAN_ROOT="/cluster/project/cvg/data/embodiedscan"
ANSWER_FILE="/cluster/home/fbondi/ross3d/results/sqa3d.jsonl"
OUTPUT_FILE="/cluster/home/fbondi/ross3d/results/sqa3d.csv"

mkdir -p "/cluster/home/fbondi/ross3d/results"
#rm -fr $ANWSER_FILE

echo "=============================="
echo " Evaluation for SQA3D"
echo " Model checkpoint: $CKPT"
echo " Frame sampling:   $FRAME_STRATEGY"
echo " Max frames:       $MAX_FRAMES"
echo "=============================="

python3 ross3d/eval/model_sqa3d.py \
    --model-path $CKPT \
    --video-folder $DATA_ROOT \
    --embodiedscan-folder $EMBODIEDSCAN_ROOT \
    --n_gpu 1 \
    --question-file /cluster/project/cvg/data/processed/sqa3d_test_llava_style.json \
    --conv-mode qwen_1_5 \
    --answer-file $ANSWER_FILE \
    --frame_sampling_strategy $2 \
    --max_frame_num $3 \
    --overwrite_cfg true

# --- VALUTAZIONE RISULTATI ---
if [ -f "$ANSWER_FILE" ]; then
    echo "Evaluating results and saving to $OUTPUT_FILE"
    python3 ross3d/eval/eval_sqa3d.py \
        --input-file "$ANSWER_FILE" \
        --output-file "$OUTPUT_FILE"
else
    echo "[ERROR] Output file $ANSWER_FILE non trovato, inferenza fallita."
    exit 1
fi
