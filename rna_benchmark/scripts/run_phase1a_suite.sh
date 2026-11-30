#!/usr/bin/env bash
# Batch runner for Phase 1A tasks on Linux GPU servers.
# Usage:
#   RNA_BENCH_DATA_ROOT=/data/rna_bench_data GPU=0 bash scripts/run_phase1a_suite.sh unirna_l16 onehot_cnn
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BENCH_ROOT}"

GPU="${GPU:-0}"
DATA_ROOT="${RNA_BENCH_DATA_ROOT:-data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/benchmark}"

if [ "$#" -eq 0 ]; then
  MODELS=("onehot_cnn" "kmer_mlp")
  echo "[INFO] No models specified on CLI; defaulting to scratch baselines: ${MODELS[*]}"
else
  MODELS=("$@")
fi

TASKS=(
  "configs/tasks/t04_beacon_crispr_on.yaml"
  "configs/tasks/t07_rnaloc_mirna.yaml"
  "configs/tasks/t01_beacon_mrl.yaml"
  "configs/tasks/t03_beacon_switches.yaml"
  "configs/tasks/t02_beacon_isoform.yaml"
  "configs/tasks/t05_beacon_modif_m6a.yaml"
  "configs/tasks/t06_beacon_modif_12cls.yaml"
)

for task_cfg in "${TASKS[@]}"; do
  for model_name in "${MODELS[@]}"; do
    model_cfg="configs/models/${model_name}.yaml"
    if [ ! -f "${model_cfg}" ]; then
      echo "[ERROR] Model config not found: ${model_cfg}" >&2
      exit 1
    fi
    echo "=================================================================="
    echo "[RUN] task=${task_cfg} | model=${model_cfg} | gpu=${GPU}"
    echo "=================================================================="
    python scripts/run_sweep.py \
      --task_config "${task_cfg}" \
      --model_config "${model_cfg}" \
      --data_root "${DATA_ROOT}" \
      --output_root "${OUTPUT_ROOT}" \
      --gpu "${GPU}"
  done
done

python scripts/aggregate_results.py --output_root "${OUTPUT_ROOT}"
