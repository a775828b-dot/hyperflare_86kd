#!/usr/bin/env bash
# HyperFlare single-instance TP8 orchestrator for DeepSeek-V4.1-Flash-1214
# (8x RTX PRO 5000 72GB / 6000D / 6000 Blackwell + 1x Engram in RAM + ZKV1 RAM KV offload).

set -euo pipefail

# TP8 serving opens >1,024 file descriptors across 8 ranks, connections, and prefix-cache slabs.
ulimit -Sn 65536 2>/dev/null || ulimit -Sn "$(ulimit -Hn)" 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

FLARE_BIN="${FLARE_BIN:-${HYPERFLARE_ROOT}/bin/flare}"
DEFAULT_TP8_CORE="${HYPERFLARE_ROOT}/cores/ds41-1214-tp8-c48"
if [ ! -e "${DEFAULT_TP8_CORE}" ]; then
  DEFAULT_TP8_CORE="${HYPERFLARE_ROOT}/cores/ds41-1214-tp8.safetensors"
fi
CORE_PATH="${CORE_PATH:-${DEFAULT_TP8_CORE}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
NUMA_NODES="${NUMA_NODES:-0,1}"
NUMA_MEM_POLICY="${NUMA_MEM_POLICY:-interleave}"
HOST_RAM_GIB="${HOST_RAM_GIB:-2228}"
MIN_HOST_HEADROOM_GIB="${MIN_HOST_HEADROOM_GIB:-256}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-48}"
ENGRAM_STORAGE="${ENGRAM_STORAGE:-ram}"
PREFIX_CACHE_GIB="${PREFIX_CACHE_GIB:-1728}"
PREFIX_CACHE_BG_BATCH_MIB="${PREFIX_CACHE_BG_BATCH_MIB:-16}"
KV_COMPRESSION="${KV_COMPRESSION:-cpu}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-balanced}"
MTP_DRAFTS="${MTP_DRAFTS:-7}"
if [ -z "${MTP_TOKEN_BUDGET:-}" ]; then
  if [ "${MAX_CONCURRENCY}" -gt 32 ]; then
    MTP_TOKEN_BUDGET="240"
  else
    MTP_TOKEN_BUDGET="160"
  fi
fi
MTP_ALPHA="${MTP_ALPHA:-1.0}"
GPU_RESERVE_GIB="${GPU_RESERVE_GIB:-4.5}"
KV_CACHE_EXTEND="${KV_CACHE_EXTEND:-}"
LOG_DIR="${LOG_DIR:-${HYPERFLARE_ROOT}/logs}"
LOCK_FILE="${LOCK_FILE:-${HYPERFLARE_ROOT}/hyperflare-tp8.lock}"

mkdir -p "${LOG_DIR}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: another start-hyperflare-tp8.sh instance holds ${LOCK_FILE}" >&2
  exit 1
fi

if [ ! -x "${FLARE_BIN}" ]; then
  echo "ERROR: flare binary not found at ${FLARE_BIN}" >&2
  exit 1
fi
if [ ! -e "${CORE_PATH}" ]; then
  echo "ERROR: runtime core not found at ${CORE_PATH}. Run deploy/export-ds41-tp8.sh first." >&2
  exit 1
fi

# Verify all 8 target GPUs are free (< 2048 MiB)
IFS=',' read -ra GPU_LIST <<< "${GPUS}"
for g in "${GPU_LIST[@]}"; do
  used="$(nvidia-smi --id="${g}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  if [ "${used:-99999}" -gt 2048 ]; then
    echo "ERROR: GPU ${g} is using ${used} MiB (> 2048 MiB). Refusing to launch." >&2
    exit 1
  fi
done

export FLARE_BIN CORE_PATH SERVED_MODEL_NAME HOST PORT GPUS NUMA_NODES NUMA_MEM_POLICY \
       HOST_RAM_GIB MIN_HOST_HEADROOM_GIB MAX_CONCURRENCY ENGRAM_STORAGE \
       PREFIX_CACHE_GIB PREFIX_CACHE_BG_BATCH_MIB KV_COMPRESSION SCHEDULER_POLICY \
       MTP_DRAFTS MTP_TOKEN_BUDGET MTP_ALPHA GPU_RESERVE_GIB KV_CACHE_EXTEND

eval "$(PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}" python3 - << 'PY'
import json, os, shlex
from hyperflare_86kd.ram_offload import build_tp8_instance, summarize_tp8

inst = build_tp8_instance(
    max_concurrency=int(os.environ["MAX_CONCURRENCY"]),
    engram_storage=os.environ["ENGRAM_STORAGE"],
    prefix_cache_memory_gib=int(os.environ["PREFIX_CACHE_GIB"]),
    lossless_kv_compression=os.environ["KV_COMPRESSION"],
    scheduler_policy=os.environ["SCHEDULER_POLICY"],
    mtp_draft_tokens=int(os.environ["MTP_DRAFTS"]),
    mtp_token_budget=int(os.environ["MTP_TOKEN_BUDGET"]),
    mtp_alpha=float(os.environ["MTP_ALPHA"]),
    gpu_memory_reserve_gib=float(os.environ["GPU_RESERVE_GIB"]),
    prefix_cache_background_batch_mib=int(os.environ["PREFIX_CACHE_BG_BATCH_MIB"]),
    host_ram_gib=float(os.environ["HOST_RAM_GIB"]),
    min_host_headroom_gib=float(os.environ["MIN_HOST_HEADROOM_GIB"]),
    port=int(os.environ["PORT"]),
    gpus=os.environ["GPUS"],
    numa_nodes=os.environ["NUMA_NODES"],
    numa_mem_policy=os.environ["NUMA_MEM_POLICY"],
    kv_cache_extend=os.environ.get("KV_CACHE_EXTEND") or None,
)
summary = summarize_tp8(inst)
cmd = inst.numactl_prefix() + [os.environ["FLARE_BIN"]] + inst.flare_args(
    os.environ["CORE_PATH"],
    host=os.environ["HOST"],
    served_model_name=os.environ["SERVED_MODEL_NAME"],
)
print(f"MEM_GUARD_SUMMARY={shlex.quote(json.dumps(summary, ensure_ascii=False))}")
print("CMD=(" + " ".join(shlex.quote(x) for x in cmd) + ")")
PY
)"

echo "[hyperflare-tp8] mem_guard OK: ${MEM_GUARD_SUMMARY}"

# Drop stale page cache on CORE_PATH so large host prefix slabs allocate with Swap == 0
python3 - "${CORE_PATH}" << 'PY' || true
import os, sys
p = sys.argv[1]
if os.path.isfile(p):
    fd = os.open(p, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    print(f"[hyperflare-tp8] posix_fadvise DONTNEED dropped page cache on {p}")
PY

STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="${LOG_DIR}/tp8-${STAMP}.log"
echo "[hyperflare-tp8] launching TP8 on GPUs ${GPUS} (:${PORT}) -> ${LOG_FILE}"
exec "${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"
