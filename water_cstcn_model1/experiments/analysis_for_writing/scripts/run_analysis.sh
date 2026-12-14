#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_DIR"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=2024
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
source /home/ouc1/miniconda3/etc/profile.d/conda.sh
conda activate groundwater_huaji
ANA_DIR="$PROJECT_DIR/experiments/analysis_for_writing"
mkdir -p "$ANA_DIR/logs" "$ANA_DIR/tables" "$ANA_DIR/figures"

"$CONDA_PREFIX/bin/python" -u -B "$ANA_DIR/scripts/eval_significance_and_regimes.py" \
  > "$ANA_DIR/logs/eval_significance_and_regimes.log" 2>&1

"$CONDA_PREFIX/bin/python" -u -B "$ANA_DIR/scripts/probe_hydro_mechanisms.py" \
  > "$ANA_DIR/logs/probe_hydro_mechanisms.log" 2>&1
