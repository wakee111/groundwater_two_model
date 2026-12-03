#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOPIC_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd -- "$TOPIC_DIR/../../.." && pwd)"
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
mkdir -p "$TOPIC_DIR/logs" "$TOPIC_DIR/checkpoints"
LOG_PATH="$TOPIC_DIR/logs/12_s26_13_4_2_1.log"
if [[ ! /proc/self/fd/1 -ef "$LOG_PATH" ]]; then
  set -o noclobber
  exec > "$LOG_PATH" 2>&1
  set +o noclobber
fi
exec "$CONDA_PREFIX/bin/python" -u -B train.py \
  --exp-dir experiments/simplify \
  --checkpoint "$TOPIC_DIR/checkpoints/12_s26_13_4_2_1.checkpoint" \
  --lock-file "${BASH_SOURCE[0]}" \
  --model-kwargs '{"d_model": 128, "n_heads": 4, "d_ff": 256, "scales": [26, 13, 4, 2, 1], "n_harmonics": 6, "tcn_kernels": [3, 7, 15], "tcn_layers": 2, "decay_mode": "all", "decay_init": 0.0, "state_mode": "unified", "shared_scale_ops": false, "use_dualnorm": true, "use_tcn": true, "use_spectral": true, "floor_mode": "scalar"}' \
  --seq-len 52 --pred-len 12 --enc-in 16 --c-out 1 --target GWL \
  --seed 2024 --epochs 20 --patience 5 --batch-size 512 --workers 2 \
  --learning-rate 0.001 --minimum-lr 0.0 --lr-schedule cosine --adam-epsilon 0.0001 --weight-decay 0.0001 --grad-clip 1.0 \
  --hidden-size 128 --num-layers 1 --dropout 0.2 \
  --strict-determinism --gpu-candidates 0,1 --eval-split both "$@"
