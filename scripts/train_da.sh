#!/bin/bash
# Domain adaptation training script for SFG (RLT -> BagOfLies).
#
# Usage:
#   bash scripts/train_da.sh [DATA_ROOT] [LOG_DIR]

set -e
cd "$(dirname "$0")/.."

DATA_ROOT="${1:-./data}"
LOG_DIR="${2:-./logs/da}"

GPU="${CUDA_VISIBLE_DEVICES:-0}"

CUDA_VISIBLE_DEVICES=$GPU python train_test_feature.py \
    --train_dataset RLT \
    --train_list "$DATA_ROOT/RLT_features.pkl" \
    --test_dataset BagOfLies \
    --test_list "$DATA_ROOT/BgOL_test_features.pkl" \
    --fusion_type attention \
    --modalities vaf \
    --fea_dim 128 \
    --domain_adaptation \
    --lambda_adv 0.1 \
    --lambda_entropy 0.0 \
    --epochs 30 \
    --batchsize 16 \
    --lr 0.0001 \
    --log "$LOG_DIR"
