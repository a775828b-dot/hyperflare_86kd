#!/usr/bin/env bash
# HyperFlare 4+4 (2xTP4) dual-instance orchestrator for tf500 (8x RTX PRO 6000D).
#
# Launches:
#   - Instance A: NUMA 0, GPUs 0,1,2,3 -> 127.0.0.1:30001
#   - Instance B: NUMA 1, GPUs 4,5,6,7 -> 127.0.0.1:30002
#
# Features:
#   - flock anti-reentrancy
#   - Per-NUMA mem_guard validation before launching
#   - Restart-clean RAM prefix cache offload (--prefix-cache-memory + CPU ZKV1 lossless compression)
#   - Atomic shutdown: SIGTERM/SIGINT or unexpected exit of either instance stops both cleanly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=env.sh
source "${SCRIPT_DIR}/env.sh"

FLARE_BIN="${FLARE_BIN:-${HYPERFLARE_ROOT}/bin/flare}"
CORE_PATH="${CORE_PATH:-${HYPERFLARE_ROOT}/cores/ds41-86kd-tp4.safetensors}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1017}"
HOST="${HOST:-127.0.0.1}"
PORT_A="${PORT_A:-30001}"
PORT_B="${PORT_B:-30002}"
GPUS_A="${GPUS_A:-0,1,2,3}"
GPUS_B="${GPUS_B:-4,5,6,7}"
NUMA_A="${NUMA_A:-0}"
NUMA_B="${NUMA_B:-1}"
# membind (Intel/AMD NPS1), interleave (AMD NPS2/NPS4 multi-node e.g. NUMA_A=0,1,2,3), preferred, or none
NUMA_MEM_POLICY="${NUMA_MEM_POLICY:-membind}"
SOCKET_RAM_GIB="${SOCKET_RAM_GIB:-512}"
MIN_SOCKET_HEADROOM_GIB="${MIN_SOCKET_HEADROOM_GIB:-64}"
PER_INST_CONCURRENCY="${PER_INST_CONCURRENCY:-16}"
ENGRAM_STORAGE="${ENGRAM_STORAGE:-ram}"
PREFIX_CACHE_GIB="${PREFIX_CACHE_GIB:-200}"
PREFIX_CACHE_BG_BATCH_MIB="${PREFIX_CACHE_BG_BATCH_MIB:-16}"
KV_COMPRESSION="${KV_COMPRESSION:-cpu}"
SCHEDULER_POLICY="${SCHEDULER_POLICY:-balanced}"
MTP_DRAFTS="${MTP_DRAFTS:-7}"
MTP_TOKEN_BUDGET="${MTP_TOKEN_BUDGET:-80}"
MTP_ALPHA="${MTP_ALPHA:-1.0}"
GPU_RESERVE_GIB="${GPU_RESERVE_GIB:-0.5}"
if [ -d "/data/xtier-86kd-console" ]; then
  DEFAULT_LOCK="/data/xtier-86kd-console/backend-active.lock"
else
  DEFAULT_LOCK="${HYPERFLARE_ROOT}/run/backend-active.lock"
fi
LOCK_FILE="${LOCK_FILE:-${DEFAULT_LOCK}}"
LOG_DIR="${LOG_DIR:-${HYPERFLARE_ROOT}/logs}"
MAX_EXISTING_GPU_MIB="${MAX_EXISTING_GPU_MIB:-2048}"

mkdir -p "${LOG_DIR}" "$(dirname "${LOCK_FILE}")"

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: another inference backend holds ${LOCK_FILE}; stop it before starting HyperFlare 4+4." >&2
  exit 1
fi

# Mutual-exclusion guard: refuse to launch if SGLang or any target GPU (>2 GiB) is still active
if pgrep -u "$(id -u)" -f "sglang\.launch_server" >/dev/null 2>&1; then
  echo "ERROR: XTier SGLang backend is still running; stop ds41-86kd first." >&2
  exit 1
fi
IFS=',' read -ra TARGET_GPUS <<< "${GPUS_A},${GPUS_B}"
for g in "${TARGET_GPUS[@]}"; do
  used="$(nvidia-smi --id="${g}" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' || echo 0)"
  if [ "${used:-0}" -gt "${MAX_EXISTING_GPU_MIB}" ]; then
    echo "ERROR: GPU ${g} still has ${used} MiB allocated (> ${MAX_EXISTING_GPU_MIB} MiB); refusing dual launch." >&2
    exit 1
  fi
done

if [ ! -x "${FLARE_BIN}" ]; then
  echo "ERROR: flare binary not found or not executable: ${FLARE_BIN}" >&2
  exit 1
fi
if [ ! -e "${CORE_PATH}" ]; then
  echo "ERROR: runtime core not found: ${CORE_PATH}" >&2
  echo "Hint: run deploy/export-86kd-tp4.sh during a maintenance window first." >&2
  exit 1
fi

# Export all resolved parameters so the Python mem_guard helper sees defaults too
export FLARE_BIN CORE_PATH SERVED_MODEL_NAME HOST PORT_A PORT_B GPUS_A GPUS_B NUMA_A NUMA_B NUMA_MEM_POLICY \
       SOCKET_RAM_GIB MIN_SOCKET_HEADROOM_GIB PER_INST_CONCURRENCY ENGRAM_STORAGE \
       PREFIX_CACHE_GIB PREFIX_CACHE_BG_BATCH_MIB KV_COMPRESSION SCHEDULER_POLICY \
       MTP_DRAFTS MTP_TOKEN_BUDGET MTP_ALPHA GPU_RESERVE_GIB

# Validate per-NUMA mem_guard and generate exact per-instance argv via Python helper
eval "$(PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}" python3 - << 'PY'
import os, shlex, json
from hyperflare_86kd.ram_offload import build_tf500_pair, summarize_pair

inst_a, inst_b = build_tf500_pair(
    per_instance_concurrency=int(os.environ["PER_INST_CONCURRENCY"]),
    engram_storage=os.environ["ENGRAM_STORAGE"],
    prefix_cache_memory_gib=int(os.environ["PREFIX_CACHE_GIB"]),
    lossless_kv_compression=os.environ["KV_COMPRESSION"],
    scheduler_policy=os.environ["SCHEDULER_POLICY"],
    mtp_draft_tokens=int(os.environ["MTP_DRAFTS"]),
    mtp_token_budget=int(os.environ["MTP_TOKEN_BUDGET"]),
    mtp_alpha=float(os.environ["MTP_ALPHA"]),
    gpu_memory_reserve_gib=float(os.environ["GPU_RESERVE_GIB"]),
    prefix_cache_background_batch_mib=int(os.environ["PREFIX_CACHE_BG_BATCH_MIB"]),
    socket_ram_gib=float(os.environ["SOCKET_RAM_GIB"]),
    min_socket_headroom_gib=float(os.environ["MIN_SOCKET_HEADROOM_GIB"]),
    port_a=int(os.environ["PORT_A"]),
    port_b=int(os.environ["PORT_B"]),
    gpus_a=os.environ["GPUS_A"],
    gpus_b=os.environ["GPUS_B"],
    numa_a=os.environ["NUMA_A"],
    numa_b=os.environ["NUMA_B"],
    numa_mem_policy=os.environ["NUMA_MEM_POLICY"],
)
summary = summarize_pair(inst_a, inst_b)
core = os.environ["CORE_PATH"]
host = os.environ["HOST"]
flare = os.environ["FLARE_BIN"]
served = os.environ["SERVED_MODEL_NAME"]

cmd_a = inst_a.numactl_prefix() + [flare] + inst_a.flare_args(core, host=host, served_model_name=served)
cmd_b = inst_b.numactl_prefix() + [flare] + inst_b.flare_args(core, host=host, served_model_name=served)

print(f"MEM_GUARD_SUMMARY={shlex.quote(json.dumps(summary, ensure_ascii=False))}")
print("CMD_A=(" + " ".join(shlex.quote(x) for x in cmd_a) + ")")
print("CMD_B=(" + " ".join(shlex.quote(x) for x in cmd_b) + ")")
PY
)"

echo "[hyperflare-4x2] mem_guard OK: ${MEM_GUARD_SUMMARY}"
# Drop stale page cache on CORE_PATH so dual NUMA 200G host prefix slabs allocate cleanly with Swap == 0
python3 - "${CORE_PATH}" << 'PY' || true
import os, sys
p = sys.argv[1]
targets = []
if os.path.isfile(p):
    targets.append(p)
elif os.path.isdir(p):
    for root in (p, "/data/hyperflare/cache/cores/blobs"):
        if os.path.isdir(root):
            for dp, _, fns in os.walk(root):
                for fn in fns:
                    fp = os.path.join(dp, fn)
                    try:
                        if os.path.getsize(fp) >= 16 * 1024 * 1024:
                            targets.append(fp)
                    except OSError:
                        pass
evicted = 0
for fp in targets:
    try:
        fd = os.open(fp, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            evicted += 1
        finally:
            os.close(fd)
    except OSError:
        pass
print(f"[hyperflare-4x2] posix_fadvise DONTNEED dropped page cache on {evicted} file(s)")
PY
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_A="${LOG_DIR}/instance-a-numa0-${STAMP}.log"
LOG_B="${LOG_DIR}/instance-b-numa1-${STAMP}.log"

PID_A=""
PID_B=""

cleanup() {
  local rc=$?
  trap - TERM INT EXIT
  echo "[hyperflare-4x2] shutting down dual instances (rc=${rc})..."
  for p in "${PID_A}" "${PID_B}"; do
    if [ -n "${p}" ] && kill -0 "${p}" 2>/dev/null; then
      kill -TERM "${p}" 2>/dev/null || true
    fi
  done
  for _ in $(seq 1 30); do
    alive=0
    for p in "${PID_A}" "${PID_B}"; do
      if [ -n "${p}" ] && kill -0 "${p}" 2>/dev/null; then
        alive=1
      fi
    done
    [ "${alive}" -eq 0 ] && break
    sleep 1
  done
  for p in "${PID_A}" "${PID_B}"; do
    if [ -n "${p}" ] && kill -0 "${p}" 2>/dev/null; then
      kill -KILL "${p}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  exit "${rc}"
}
trap cleanup TERM INT EXIT

echo "[hyperflare-4x2] starting Instance A (NUMA ${NUMA_A}, policy=${NUMA_MEM_POLICY}, GPU ${GPUS_A}, :${PORT_A}) -> ${LOG_A}"
"${CMD_A[@]}" >> "${LOG_A}" 2>&1 &
PID_A=$!

echo "[hyperflare-4x2] starting Instance B (NUMA ${NUMA_B}, policy=${NUMA_MEM_POLICY}, GPU ${GPUS_B}, :${PORT_B}) -> ${LOG_B}"
"${CMD_B[@]}" >> "${LOG_B}" 2>&1 &
PID_B=$!

echo "[hyperflare-4x2] launched PID_A=${PID_A} PID_B=${PID_B}"

# Wait until either child exits; if either dies unexpectedly, tear down both cleanly.
wait -n "${PID_A}" "${PID_B}"
EXIT_CODE=$?
echo "[hyperflare-4x2] one instance exited (code=${EXIT_CODE}); stopping peer instance." >&2
exit "${EXIT_CODE}"
