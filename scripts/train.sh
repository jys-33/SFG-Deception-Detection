#!/bin/bash
# Multi-dataset joint training script for SFG.
#
# Usage:
#   bash scripts/train.sh [DATA_ROOT] [LOG_DIR]
#
# Default data root is ./data; default log dir is ./logs/multi

set -e
cd "$(dirname "$0")/.."

DATA_ROOT="${1:-./data}"
LOG_DIR="${2:-./logs/multi}"

GPU="${CUDA_VISIBLE_DEVICES:-0}"

CUDA_VISIBLE_DEVICES=$GPU python train_multi_dataset.py \
    --data_root "$DATA_ROOT" \
    --train_datasets RLT BagOfLies MU3D \
    --test_dataset BagOfLies \
    --fusion_type attention \
    --modalities vaf \
    --fea_dim 128 \
    --num_prototypes 8 \
    --lambda_proto 0.1 \
    --proto_temp 0.1 \
    --proto_momentum 0.9 \
    --epochs 20 \
    --batchsize 16 \
    --lr 0.0001 \
    --log "$LOG_DIR"
