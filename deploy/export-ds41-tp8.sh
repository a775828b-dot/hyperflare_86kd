#!/usr/bin/env bash
# Export a single-instance TP8 runtime core for DeepSeek-V4.1-Flash-1214
# (8x RTX PRO 5000 72GB / PRO 6000D 84GB / PRO 6000 96GB Blackwell SM120).
#
# Defaults unlock the native prefill & vision settings sacrificed on 84GB 4+4:
#   - TP8 with `288 -> 320` n64_repack zero-padding (+9M GPU KV vs 384, 5 k64 MMA beats)
#   - --row-shard-prefill + --row-shard-attention ON
#   - --prefill-chunk-size 16384 (native)
#   - --image-concurrency 8 (Vision ON)
#   - --max-concurrency 48 (default; DSpark 7-draft, auto cap=320/budget=112; override =32 -> 256/96)
#
# Safety guard: aborts immediately if GPUs 0-7 currently hold > 2048 MiB VRAM.

set -euo pipefail

# TP8 export opens ~1,750+ file descriptors across 8 ranks and cached blob leases.
ulimit -Sn 65536 2>/dev/null || ulimit -Sn "$(ulimit -Hn)" 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

MODEL_DIR="${MODEL_DIR:-/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1214}"
OUT_CORE="${OUT_CORE:-${HYPERFLARE_ROOT}/cores/ds41-1214-tp8.safetensors}"
VENV_DIR="${VENV_DIR:-${HYPERFLARE_ROOT}/venv}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-48}"
PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
if [ "${MAX_CONCURRENCY}" -ge 48 ]; then
  _DEFAULT_SPEC_CAP=320
  _DEFAULT_SPEC_BUDGET=112
else
  _DEFAULT_SPEC_CAP=256
  _DEFAULT_SPEC_BUDGET=96
fi
SPEC_CAP="${SPEC_CAP:-${_DEFAULT_SPEC_CAP}}"
SPEC_BUDGET="${SPEC_BUDGET:-${_DEFAULT_SPEC_BUDGET}}"
IMAGE_CONCURRENCY="${IMAGE_CONCURRENCY:-8}"
ROW_SHARD_PREFILL="${ROW_SHARD_PREFILL:-1}"
ROW_SHARD_ATTENTION="${ROW_SHARD_ATTENTION:-1}"
PACKED_PREFILL="${PACKED_PREFILL:-1}"
EXPERT_SCALE_COMPRESSION="${EXPERT_SCALE_COMPRESSION:-native}"
AUTOTUNE_EFFORT="${AUTOTUNE_EFFORT:-default}"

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

echo "=== [3/4] Running ignition-ds41-tp8 export (TP8, C=${MAX_CONCURRENCY}, chunk=${PREFILL_CHUNK}, row_shard_attn=${ROW_SHARD_ATTENTION}, Vision=${IMAGE_CONCURRENCY}, DSpark=7) ==="
if [ ! -x "${VENV_DIR}/bin/ignition-ds41-tp8" ]; then
  echo "ERROR: ${VENV_DIR}/bin/ignition-ds41-tp8 not found. Install hyperflare_86kd editable in ${VENV_DIR}." >&2
  exit 1
fi

export B12X_SM120_CONSUMER_PDL="${B12X_SM120_CONSUMER_PDL:-1}"
export B12X_MHC_PDL="${B12X_MHC_PDL:-1}"
export B12X_SM120_DSMEM_SPLIT="${B12X_SM120_DSMEM_SPLIT:-1}"
export B12X_TC_GEMV_DSMEM_SPLIT="${B12X_TC_GEMV_DSMEM_SPLIT:-1}"
# On iommu=pt + RelaxedOrdering=1 + RMPcieP2PType=2 TP8 hosts (`flare doctor` 8/8 PASS),
# fused Lamport rsag AllReduce + ClusterMhcPostYNorm runs in 7.12us (M=8) / 10.48us (M=16) /
# 19.32us (M=32) with cos=0.999995 vs FP32. Set to 1 only on IOMMU=DMA-FQ hosts.
export HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT="${HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT:-0}"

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
  --expert-scale-compression "${EXPERT_SCALE_COMPRESSION}"
  --draft-head-quantization nvfp4
  --markov-head-quantization fp8
  --vocabulary-parallel-sampling
  --autotune-effort "${AUTOTUNE_EFFORT}"
)
if [ "${ROW_SHARD_PREFILL}" = "1" ]; then
  EXPORT_ARGS+=(--row-shard-prefill)
fi
if [ "${ROW_SHARD_ATTENTION}" = "1" ]; then
  EXPORT_ARGS+=(--row-shard-attention)
fi
if [ "${PACKED_PREFILL}" = "1" ]; then
  EXPORT_ARGS+=(--packed-prefill)
fi
if [ -n "${TUNING_GPUS:-}" ]; then
  EXPORT_ARGS+=(--tuning-gpus "${TUNING_GPUS}")
fi

LOG_FILE="${HYPERFLARE_ROOT}/logs/export-ds41-tp8-$(date +%Y%m%d-%H%M%S).log"
echo "Export log: ${LOG_FILE}"
"${VENV_DIR}/bin/ignition-ds41-tp8" "${EXPORT_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"

CACHE_ENTRY="$(grep -Eo '(/data/hyperflare/cache|/home/[^ ]+/\.cache/flare)/cores/[^[:space:]]+' "${LOG_FILE}" | tail -n 1 || true)"
if [ -z "${CACHE_ENTRY}" ]; then
  echo "WARNING: Could not auto-parse CACHE_ENTRY from export log; inspect ${LOG_FILE} and run:" >&2
  echo "  ${VENV_DIR}/bin/ignition-ds41-tp8 convert <CACHE_ENTRY> --form packed --output ${OUT_CORE}" >&2
  exit 0
fi

echo "=== [4/4] Packing standalone runtime core -> ${OUT_CORE} ==="
"${VENV_DIR}/bin/ignition-ds41-tp8" convert "${CACHE_ENTRY}" --form packed --output "${OUT_CORE}"
ls -lh "${OUT_CORE}"
echo "=== EXPORT_DONE: ${OUT_CORE} ==="
