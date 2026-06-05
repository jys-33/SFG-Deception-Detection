#!/bin/bash
# Generate the inference demo animation.
#
# Usage:
#   bash scripts/demo.sh [CHECKPOINT] [DATA_ROOT] [OUTPUT]

set -e
cd "$(dirname "$0")/.."

CKPT="${1:-./logs/multi/best_model.pt}"
DATA_ROOT="${2:-./data}"
OUT="${3:-./demo_sfg.mp4}"

GPU="${CUDA_VISIBLE_DEVICES:-0}"

# Step 1: extract inference results
CUDA_VISIBLE_DEVICES=$GPU python demo_extract.py \
    --checkpoint "$CKPT" \
    --test_dataset BoxOfLies \
    --data_root "$DATA_ROOT" \
    --num_samples 6 \
    --output ./demo_data.npz

# Step 2: render animation
python demo_animate.py \
    --input ./demo_data.npz \
    --output "$OUT" \
    --fps 10 --dpi 100
