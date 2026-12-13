#!/usr/bin/env bash
# Maintenance-window ONLY script: exports an 84GB RTX PRO 6000D TP4 runtime core
# from the local /data/models/DeepSeek-V4.1-Flash-1017 checkpoint.
#
# Safety guard: aborts immediately if GPUs 0-3 currently hold > 2048 MiB VRAM
# (preventing accidental execution while live xtier_86kd is serving).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

MODEL_DIR="${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1017}"
OUT_CORE="${OUT_CORE:-${HYPERFLARE_ROOT}/cores/ds41-86kd-tp4.safetensors}"
VENV_DIR="${VENV_DIR:-${HYPERFLARE_ROOT}/venv}"
GPUS="${GPUS:-0,1,2,3}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-16}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"
SPEC_CAP="${SPEC_CAP:-128}"
SPEC_BUDGET="${SPEC_BUDGET:-64}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-4}"
ROW_SHARD_ATTENTION="${ROW_SHARD_ATTENTION:-0}"

echo "=== [1/4] Safety Guard: checking GPUs ${GPUS} are free (< 2048 MiB used) ==="
IFS=',' read -ra GPU_LIST <<< "${GPUS}"
for g in "${GPU_LIST[@]}"; do
  used="$(nvidia-smi --id="${g}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [ "${used:-99999}" -gt 2048 ]; then
    echo "ERROR: GPU ${g} is currently using ${used} MiB (> 2048 MiB). Stop live service before exporting!" >&2
    exit 1
  fi
done
echo "All target GPUs (${GPUS}) are free."

echo "=== [2/4] Verifying local checkpoint ${MODEL_DIR} ==="
if [ ! -f "${MODEL_DIR}/config.json" ]; then
  echo "ERROR: Local checkpoint missing at ${MODEL_DIR}" >&2
  exit 1
fi
mkdir -p "$(dirname "${OUT_CORE}")" "${HYPERFLARE_ROOT}/logs"

echo "=== [3/4] Running ignition-86kd export (TP4, C=${MAX_CONCURRENCY}, chunk=${PREFILL_CHUNK}, Vision=${IMAGE_CONCURRENCY}, DSpark=7) ==="
if [ ! -x "${VENV_DIR}/bin/ignition-86kd" ]; then
  echo "ERROR: ${VENV_DIR}/bin/ignition-86kd not found. Prepare Python ignition venv first." >&2
  exit 1
fi

export B12X_SM120_CONSUMER_PDL="${B12X_SM120_CONSUMER_PDL:-1}"
export B12X_MHC_PDL="${B12X_MHC_PDL:-1}"
export B12X_SM120_DSMEM_SPLIT="${B12X_SM120_DSMEM_SPLIT:-1}"
export B12X_TC_GEMV_DSMEM_SPLIT="${B12X_TC_GEMV_DSMEM_SPLIT:-1}"
# Critical for non-NVSwitch / IOMMU PCIe hosts (Intel or AMD): route mHC reduces
# through autotuned twoshot_pairwise instead of hardcoded Lamport-sentinel oneshot.
# Set to 0 only if your host has NVSwitch/NVLink or confirmed fast PCIe oneshot (iommu=pt + RelaxedOrdering).
export HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT="${HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT:-1}"

EXPORT_ARGS=(
  export "${MODEL_DIR}"
  --gpus "${GPUS}"
  --max-concurrency "${MAX_CONCURRENCY}"
  --image-concurrency "${IMAGE_CONCURRENCY}"
  --prefill-chunk-size "${PREFILL_CHUNK}"
  --mtp-draft-tokens 7
  --speculative-token-capacity "${SPEC_CAP}"
  --speculative-graph-budget "${SPEC_BUDGET}"
  --mla-compute-mode bf16
  --expert-scale-compression csf
  --draft-head-quantization nvfp4
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --autotune-effort default
  --row-shard-prefill
  --packed-prefill
)
if [ -n "${TUNING_GPUS:-}" ]; then
  EXPORT_ARGS+=(--tuning-gpus "${TUNING_GPUS}")
fi
if [ "${ROW_SHARD_ATTENTION}" = "1" ]; then
  EXPORT_ARGS+=(--row-shard-attention)
fi

LOG_FILE="${HYPERFLARE_ROOT}/logs/export-86kd-tp4-$(date +%Y%m%d-%H%M%S).log"
echo "Export log: ${LOG_FILE}"
"${VENV_DIR}/bin/ignition-86kd" "${EXPORT_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

CACHE_ENTRY="$(grep -Eo '(/data/hyperflare/cache|/home/[^ ]+/\.cache/flare)/cores/[^[:space:]]+' "${LOG_FILE}" | tail -n 1 || true)"
if [ -z "${CACHE_ENTRY}" ]; then
  echo "WARNING: Could not auto-parse CACHE_ENTRY from export log; inspect ${LOG_FILE} and run:" >&2
  echo "  ${VENV_DIR}/bin/ignition-86kd convert <CACHE_ENTRY> --form packed --output ${OUT_CORE}" >&2
  exit 0
fi

echo "=== [4/4] Packing standalone runtime core -> ${OUT_CORE} ==="
"${VENV_DIR}/bin/ignition-86kd" convert "${CACHE_ENTRY}" --form packed --output "${OUT_CORE}"
ls -lh "${OUT_CORE}"
echo "=== EXPORT_DONE: ${OUT_CORE} ==="
