#!/usr/bin/env bash
set -e

DATA_DIR=${1:-"/path/to/imagenet-100"}
MODEL_NAME=${2:-"dinov2_vits14"}
IPC=${3:-1}

python main.py \
  --data_dir "${DATA_DIR}" \
  --model_name "${MODEL_NAME}" \
  --num_classes 100 \
  --ipc "${IPC}" \
  --init_mode real \
  --solver_mode sample \
  --ridge_lambda 1e-2 \
  --outer_loss class_anchor \
  --temperature 0.1 \
  --iterations 2000 \
  --lr 1e-2 \
  --real_batch_size 512 \
  --eval_every 100 \
  --save_dir ./outputs
