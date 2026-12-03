#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=2024
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
source /home/ouc1/miniconda3/etc/profile.d/conda.sh
conda activate groundwater_huaji
mkdir -p "$PROJECT_DIR/baseline/ModernTCN/logs" "$PROJECT_DIR/baseline/ModernTCN/checkpoints"
LOG_PATH="$PROJECT_DIR/baseline/ModernTCN/logs/12.log"
if [[ ! /proc/self/fd/1 -ef "$LOG_PATH" ]]; then
  set -o noclobber
  exec > "$LOG_PATH" 2>&1
  set +o noclobber
fi
exec "$CONDA_PREFIX/bin/python" -u -B baseline/train.py \
  --model ModernTCN --seq-len 52 --pred-len 12 --enc-in 16 --c-out 1 --target GWL \
  --seed 2024 --epochs 20 --patience 5 --batch-size 512 --workers 2 \
  --learning-rate 0.001 --adam-epsilon 0.0001 --gpu-candidates 0 \
  --d-model 64 --e-layers 1 --ffn-ratio 8 --patch-size 4 --patch-stride 2 \
  --large-size 15 --small-size 5 --dropout 0.2 --head-dropout 0.0 "$@"
