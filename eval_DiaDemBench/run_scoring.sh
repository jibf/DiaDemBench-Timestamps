#!/bin/bash
# Judge a prediction file and print the scores.
#   bash run_scoring.sh <predictions.jsonl> <annotations_timestamps.jsonl> <video_dir> [caption|json] [parallel judge calls]
# The fourth argument says how to read "pred" (default: caption); it does not matter for structured predictions.
set -euo pipefail

CAPTION_PATH=$(realpath "$1")
GT_PATH=$(realpath "$2")
VIDEO_DIR=$(realpath "$3")
PRED_FORMAT=${4:-caption}
NUM_PROCESS=${5:-8}
SAVE_PATH="${CAPTION_PATH%.jsonl}_DiaDemBench_results.jsonl"

cd "$(dirname "$0")"
python get_judgement.py \
  --gt_path "$GT_PATH" \
  --video_dir "$VIDEO_DIR" \
  --caption_path "$CAPTION_PATH" \
  --save_path "$SAVE_PATH" \
  --pred_format "$PRED_FORMAT" \
  --num_process "$NUM_PROCESS"

python save_results.py "$SAVE_PATH"
