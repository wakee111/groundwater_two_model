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
LOG_PATH="$PROJECT_DIR/baseline/XLinear/logs/12.log"
# Honor an existing caller/nohup redirection; otherwise create the one log.
# noclobber protects earlier valid experiment logs during direct script use.
if [[ ! /proc/self/fd/1 -ef "$LOG_PATH" ]]; then
  set -o noclobber
  exec > "$LOG_PATH" 2>&1
  set +o noclobber
fi
exec "$CONDA_PREFIX/bin/python" -u -B baseline/train.py \
  --model XLinear --seq-len 52 --pred-len 12 --enc-in 16 --c-out 1 --target GWL \
  --seed 2024 --epochs 20 --patience 5 --batch-size 512 --workers 2 \
  --learning-rate 0.001 --adam-epsilon 0.0001 --gpu-candidates 0,1 \
  --d-model 512 --t-ff 128 --c-ff 16 --head-dropout 0.2 --embed-dropout 0 --t-dropout 0 --c-dropout 0 "$@"
