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
EXP_DIR="experiment/multiscale_lag"
mkdir -p "$PROJECT_DIR/$EXP_DIR/logs" "$PROJECT_DIR/$EXP_DIR/checkpoints"
LOG_PATH="$PROJECT_DIR/$EXP_DIR/logs/12_gamma_irf.log"
if [[ ! /proc/self/fd/1 -ef "$LOG_PATH" ]]; then
  set -o noclobber
  exec > "$LOG_PATH" 2>&1
  set +o noclobber
fi
exec "$CONDA_PREFIX/bin/python" -u -B train.py \
  --exp-dir "$EXP_DIR" \
  --checkpoint "$PROJECT_DIR/$EXP_DIR/checkpoints/12_gamma_irf.checkpoint" \
  --lock-file "${BASH_SOURCE[0]}" \
  --model-kwargs '{"lag_mode": "gamma_irf", "d_model": 192, "gwl_hidden_size": 96, "n_heads": 6, "d_ff": 384, "n_slow_knots": 4}' \
  --seq-len 52 --pred-len 12 --enc-in 16 --c-out 1 --target GWL \
  --seed 2024 --epochs 20 --patience 5 --batch-size 512 --workers 2 \
  --learning-rate 0.001 --minimum-lr 0.0 --lr-schedule global_lstm --adam-epsilon 0.0001 \
  --hidden-size 192 --num-layers 1 --dropout 0.2 \
  --strict-determinism --gpu-candidates 0 --eval-split both "$@"
