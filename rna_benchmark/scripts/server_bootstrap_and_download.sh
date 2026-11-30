#!/usr/bin/env bash
# Self-contained Server Data & Weights Provisioning Script
# Run 100% directly on the Linux GPU server (supports mainland China campus mirrors).
#
# Example usage on server:
#   export HF_ENDPOINT="https://hf-mirror.com"      # optional, if huggingface.co is slow/blocked
#   export GH_PROXY="https://ghfast.top"            # optional, if raw.githubusercontent.com is slow
#   export HF_TOKEN="hf_xxx"                        # required only for gated pkugrc/Uni-RNA download
#   DATA_ROOT=/data/rna_bench_data PHASE=1A bash scripts/server_bootstrap_and_download.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${BENCH_ROOT}"

DATA_ROOT="${DATA_ROOT:-${BENCH_ROOT}/data}"
UNIRNA_DIR="${UNIRNA_DIR:-${BENCH_ROOT}/weights/pkugrc_Uni-RNA}"
PHASE="${PHASE:-1A}"
PREFER_HF_MIRROR="${PREFER_HF_MIRROR:-1}"

echo "=================================================================="
echo "[1/3] Downloading Benchmark Datasets -> ${DATA_ROOT} (phase=${PHASE})"
echo "      (100% MD5/URL aligned with RNA下游任务与Benchmark.xlsx)"
echo "=================================================================="
EXTRA_FLAGS=()
if [ "${PREFER_HF_MIRROR}" = "1" ]; then
  EXTRA_FLAGS+=("--prefer_hf_mirror")
fi
python data_prep/download_datasets.py \
  --phase "${PHASE}" \
  --data_root "${DATA_ROOT}" \
  "${EXTRA_FLAGS[@]}"

echo "=================================================================="
echo "[2/3] Running Headless Server Data Preparation (splits / unzip)"
echo "=================================================================="
python data_prep/prepare_server_data.py --data_root "${DATA_ROOT}"

echo "=================================================================="
echo "[3/3] Downloading Uni-RNA Weights & Organized Test Data (if HF_TOKEN set)"
echo "=================================================================="
if [ -n "${HF_TOKEN:-}" ]; then
  python data_prep/download_unirna_hf.py \
    --local_dir "${UNIRNA_DIR}" \
    --what weights_and_data
else
  echo "[SKIP] HF_TOKEN is not set. To download gated pkugrc/Uni-RNA weights & test data:"
  echo "       HF_TOKEN=hf_xxx python data_prep/download_unirna_hf.py --local_dir ${UNIRNA_DIR}"
fi

echo ""
echo "[DONE] Server data provisioning finished! Next commands:"
echo "       python scripts/run_recommended_matrix.py --list"
echo "       python scripts/run_recommended_matrix.py --env_group unirna --tasks T06 --data_root ${DATA_ROOT} --gpu 0"
