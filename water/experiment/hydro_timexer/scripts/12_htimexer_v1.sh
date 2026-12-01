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
EXP_DIR="experiment/hydro_timexer"
mkdir -p "$PROJECT_DIR/$EXP_DIR/logs" "$PROJECT_DIR/$EXP_DIR/checkpoints"
LOG_PATH="$PROJECT_DIR/$EXP_DIR/logs/12_htimexer_v1.log"
if [[ ! /proc/self/fd/1 -ef "$LOG_PATH" ]]; then
  set -o noclobber
  exec > "$LOG_PATH" 2>&1
  set +o noclobber
fi
exec "$CONDA_PREFIX/bin/python" -u -B train.py \
  --exp-dir "$EXP_DIR" \
  --checkpoint "$PROJECT_DIR/$EXP_DIR/checkpoints/12_htimexer_v1.checkpoint" \
  --lock-file "${BASH_SOURCE[0]}" \
  --model-kwargs '{"d_model": 128, "n_heads": 4, "d_ff": 256, "n_layers": 3, "patch_len": 4, "n_harmonics": 6, "n_poly": 2, "regime_scale": 2.0}' \
  --seq-len 52 --pred-len 12 --enc-in 16 --c-out 1 --target GWL \
  --seed 2024 --epochs 20 --patience 5 --batch-size 512 --workers 2 \
  --learning-rate 0.001 --minimum-lr 0.0 --lr-schedule cosine --adam-epsilon 0.0001 --weight-decay 0.0002 --grad-clip 1.0 \
  --hidden-size 128 --num-layers 1 --dropout 0.25 \
  --strict-determinism --gpu-candidates 1 --eval-split both "$@"
