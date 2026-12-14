"""Launch card definition and lifecycle helpers for `:8100` console (HyperFlare 4+4).

Designed to plug cleanly into `/data/src/xtier_86kd/deploy/tf500_console.py`
alongside the existing `ds41-86kd` (TP8 + DP8) card without altering its
options, ports, or startup path.
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hyperflare_86kd.ram_offload import build_tf500_pair, summarize_pair

HF_MODEL_ID = "ds41-hf-4x2"
HF_1214_MODEL_ID = "ds41-1214-hf-4x2"
HF_MODEL_IDS = (HF_1214_MODEL_ID, HF_MODEL_ID)
TP8_1214_MODEL_ID = "ds41-1214-tp8"
TP8_MODEL_IDS = (TP8_1214_MODEL_ID, "ds41-86kd")
HF_PORT_A = 30001
HF_PORT_B = 30002
HF_PORTS = (HF_PORT_A, HF_PORT_B)
DEFAULT_CORE_CUSTOM = "/data/hyperflare/cores/ds41-86kd-tp4.safetensors"
DEFAULT_CORE_1214 = "/data/hyperflare/cores/ds41-1214-86kd-tp4.safetensors"
DEFAULT_CORE_GB202 = "/data/hyperflare/packages/gb202-tp4/model.safetensors"


def is_hf_model(model_id: str | None) -> bool:
    return model_id in HF_MODEL_IDS


def is_tp8_model(model_id: str | None) -> bool:
    return model_id in TP8_MODEL_IDS

HF_MODEL = {
    "id": HF_MODEL_ID,
    "order": 20,
    "name": "DeepSeek V4.1 Flash 1017 · 极速模式 V3 (4+4)",
    "code": "HyperFlare V3 · 2×TP4 · 32并发 · 21.9M GPU KV",
    "port": HF_PORT_A,
    "ports": list(HF_PORTS),
    "served": "DeepSeek-V4.1-Flash-1017",
    "spec": "DSpark 7-draft",
    "arch": "2×TP4 (NUMA0 GPU0-3 + NUMA1 GPU4-7) · Rust Helios · 21.93M FP4 KV + CPU ZKV1 卸载",
    "hardware": "RTX PRO 6000D × 8 · tf500 (0 跨 UPI)",
    "ready_timeout": 1800,
    "bench": {
        "kind": "text",
        "dec": "3,383 · 32路实测（重叠 3,666 · dsh单流 561）",
        "pre": "68,056 · 8卡冷P实测（单流 33,000）",
        "title": (
            "2026-12-13 HyperFlare 4+4 V3 深度优化 48/48 格全量实测（packed-prefill + pairwise 线程调优 + "
            "budget=80 + -512M 显存扩容 + CPU ZKV1 4.95× 无损压缩）：8 卡冷 Prefill 峰 68,056 tok/s（48/48 均 +22.9%），"
            "C=32 满并发 Decode 峰 3,383 / 重叠 3,666 tok/s，GPU 主 KV 21.93M（+13.6%，5,188 快照槽）+ "
            "400G NUMA 本地 DRAM 无损卸载（等效 ~490M+），真实 dsh 单路 560.6 / C=32 墙钟 1,492.5 tok/s，0 OOM / 0 抢占。"
        ),
    },
    "options": [
        {
            "key": "per_inst_concurrency",
            "label": "并发档位（4+4 合计）",
            "default": "16",
            "choices": [
                ["16", "32 并发（每实例 16 · 推荐）"],
                ["12", "24 并发（每实例 12 · 更稳低延迟）"],
                ["8", "16 并发（每实例 8 · 极致单流）"],
            ],
        },
        {
            "key": "engram_storage",
            "label": "Engram 词表存放",
            "default": "ram",
            "choices": [
                ["ram", "RAM 驻留（189G/槽 · 极速推荐）"],
                ["disk", "NVMe 前瞻预取（4G/槽 · 省内存扩缓存）"],
            ],
        },
        {
            "key": "prefix_cache_gib",
            "label": "内存 KV 卸载池（每槽）",
            "default": "200",
            "choices": [
                ["200", "200 GiB/槽（共 400G · CPU ZKV1 等效 ~490M+ · 推荐）"],
                ["128", "128 GiB/槽（共 256G · 高余量）"],
                ["320", "320 GiB/槽（仅限 Engram=disk）"],
                ["0", "关（仅 GPU KV 池）"],
            ],
        },
        {
            "key": "kv_compression",
            "label": "内存 KV 无损压缩",
            "default": "cpu",
            "choices": [
                ["cpu", "CPU ZKV1 无损压缩（4.95× · 零显存/SM抢占 · V3 推荐）"],
                ["off", "关（原始字节 · 400G≈120M tokens）"],
                ["gpu", "GPU GKV1 无损压缩（略慢于 CPU，仅对照用）"],
            ],
        },
        {
            "key": "scheduler_policy",
            "label": "调度策略",
            "default": "balanced",
            "choices": [
                ["balanced", "balanced · 抗插会话卡顿（推荐）"],
                ["throughput", "throughput · 批量吞吐优先"],
            ],
        },
        {
            "key": "mtp_drafts",
            "label": "DSpark 投机深度",
            "default": "7",
            "choices": [
                ["7", "7-draft · 自适应验证（推荐）"],
                ["5", "5-draft"],
                ["0", "关（仅目标模型 width=1）"],
            ],
        },
        {
            "key": "mtp_token_budget",
            "label": "MTP 验证 Token 预算",
            "default": "80",
            "choices": [
                ["80", "80（V3 实测最速 · 满载 +3.8%~5.1% · 推荐）"],
                ["96", "96（均衡）"],
                ["128", "128（V2 基线）"],
            ],
        },
        {
            "key": "core_path",
            "label": "Runtime Core 包",
            "default": DEFAULT_CORE_CUSTOM,
            "choices": [
                [DEFAULT_CORE_CUSTOM, "84G 6000D V3 定制版（packed-prefill + pairwise 调优 + Vision）"],
                [DEFAULT_CORE_GB202, "官方 gb202 预编译包（对照用）"],
            ],
        },
    ],
    "notes": [
        {
            "when": {},
            "text": "对外统一入口仍为 :8000（http://<HOST_IP>:8000/v1），现有全部 API Key、地址和模型名 DeepSeek-V4.1-Flash-1017 均无需修改；127.0.0.1:30001/30002 仅为本机内部后端。",
        },
        {
            "when": {},
            "text": "V3 默认配置：-512M 显存预留扩容至 21.93M GPU FP4 KV（每实例 10.97M / 2,594 快照槽），叠加双路 NUMA 400G DRAM + CPU ZKV1 4.95× 无损压缩（0 显存开销、Swap Δ=0），48/48 格冷 Prefill 均提速 +22.9%。",
        },
        {
            "when": {},
            "text": "与原「TP8 + DP8（64 并发 / 108M KV）」及 1214 卡片并存，可随时在启动台一键互切（自动释放全部 8 卡显存后再拉起目标模式，:8000 网关自动无缝切流）。",
        },
    ],
}


def _make_hf_1214_model() -> dict:
    spec = {
        **HF_MODEL,
        "id": HF_1214_MODEL_ID,
        "order": 5,
        "name": "DeepSeek V4.1 Flash 1214 · 极速模式 V3 (4+4)",
        "code": "HyperFlare V3 · 1214 · 2×TP4 · 32并发 · 21.9M GPU KV",
        "served": "DeepSeek-V4.1-Flash-1214",
        "options": [
            (
                {
                    "key": "core_path",
                    "label": "Runtime Core 包",
                    "default": DEFAULT_CORE_1214,
                    "choices": [
                        [DEFAULT_CORE_1214, "84G 6000D V3 1214 定制版（packed-prefill + pairwise 调优 + Vision）"],
                        [DEFAULT_CORE_CUSTOM, "84G 6000D V3 1017 定制版（回退对照）"],
                    ],
                }
                if opt["key"] == "core_path"
                else opt
            )
            for opt in HF_MODEL["options"]
        ],
        "notes": [
            {
                "when": {},
                "text": "默认推荐卡片（DeepSeek-V4.1-Flash-1214 最新权重 + V3 极速核心）：对外统一入口仍为 :8000（http://<HOST_IP>:8000/v1），模型名 DeepSeek-V4.1-Flash-1214，同时自动兼容 DeepSeek-V4.1-Flash / DeepSeek-V4.1-Flash-1017 别名。",
            },
            HF_MODEL["notes"][1],
            {
                "when": {},
                "text": "与「1214 TP8+DP8」及 1017 双模式卡片并存，可随时在启动台一键互切（自动释放全部 8 卡显存后再拉起目标模式，:8000 网关自动无缝切流）。",
            },
        ],
    }
    return spec


HF_1214_MODEL = _make_hf_1214_model()


def build(
    options: dict,
    port: int = HF_PORT_A,
    *,
    host: str = "127.0.0.1",
    served_model_name: str = "DeepSeek-V4.1-Flash-1017",
    default_core_path: str = DEFAULT_CORE_CUSTOM,
) -> tuple[dict, list[str]]:
    """Validate NUMA mem_guard and build env + command for start-hyperflare-4x2.sh."""
    per_inst = int(options.get("per_inst_concurrency", "16"))
    engram = str(options.get("engram_storage", "ram"))
    prefix_gib = int(options.get("prefix_cache_gib", "200"))
    compression = str(options.get("kv_compression", "cpu"))
    if prefix_gib == 0:
        compression = "off"
    policy = str(options.get("scheduler_policy", "balanced"))
    mtp_drafts = int(options.get("mtp_drafts", "7"))
    mtp_budget = int(options.get("mtp_token_budget", "80"))
    core_path = str(options.get("core_path", default_core_path))
    port_a = int(port)
    port_b = port_a + 1

    # Fail fast with a clear message if NUMA mem_guard would be violated
    inst_a, inst_b = build_tf500_pair(
        per_instance_concurrency=per_inst,
        engram_storage=engram,
        prefix_cache_memory_gib=prefix_gib,
        lossless_kv_compression=compression,
        scheduler_policy=policy,
        mtp_draft_tokens=mtp_drafts,
        mtp_token_budget=mtp_budget,
        mtp_alpha=1.0,
        gpu_memory_reserve_gib=0.5,
        prefix_cache_background_batch_mib=16,
        port_a=port_a,
        port_b=port_b,
    )
    _ = summarize_pair(inst_a, inst_b)

    script_path = Path(
        os.environ.get(
            "TF500_HYPERFLARE_SCRIPT",
            str(Path(__file__).resolve().parent / "start-hyperflare-4x2.sh"),
        )
    )
    env = {
        "HOST": host,
        "PORT_A": str(port_a),
        "PORT_B": str(port_b),
        "PER_INST_CONCURRENCY": str(per_inst),
        "ENGRAM_STORAGE": engram,
        "PREFIX_CACHE_GIB": str(prefix_gib),
        "PREFIX_CACHE_BG_BATCH_MIB": "16",
        "KV_COMPRESSION": compression,
        "SCHEDULER_POLICY": policy,
        "MTP_DRAFTS": str(mtp_drafts),
        "MTP_TOKEN_BUDGET": str(mtp_budget),
        "MTP_ALPHA": "1.0",
        "GPU_RESERVE_GIB": "0.5",
        "SERVED_MODEL_NAME": served_model_name,
        "CORE_PATH": core_path,
    }
    return env, ["/bin/bash", str(script_path)]


def build_1214(options: dict, port: int = HF_PORT_A, *, host: str = "127.0.0.1") -> tuple[dict, list[str]]:
    return build(
        options,
        port=port,
        host=host,
        served_model_name="DeepSeek-V4.1-Flash-1214",
        default_core_path=DEFAULT_CORE_1214,
    )


def tags(options: dict) -> list[str]:
    per_inst = int(options.get("per_inst_concurrency", "16"))
    res = [
        "HyperFlare V3",
        "2×TP4",
        f"{per_inst * 2}并发",
        "Vision",
    ]
    mtp = int(options.get("mtp_drafts", "7"))
    res.append(f"DSpark-{mtp}" if mtp > 0 else "无投机")
    engram = options.get("engram_storage", "ram")
    res.append("Engram-RAM" if engram == "ram" else "Engram-Disk")
    prefix_gib = int(options.get("prefix_cache_gib", "200"))
    if prefix_gib > 0:
        comp = options.get("kv_compression", "cpu")
        res.append(f"RAM-KV {prefix_gib * 2}G({comp})")
    if options.get("scheduler_policy", "balanced") == "balanced":
        res.append("抗卡顿")
    return res


def probe_instance_health(host: str, port: int, timeout: float = 2.0) -> bool:
    """Check one HyperFlare Helios instance `/health` (falls back to `/v1/models`)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for path in ("/health", "/v1/models"):
        try:
            req = urllib.request.Request(f"http://{host}:{port}{path}")
            with opener.open(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return True
        except (OSError, urllib.error.URLError):
            continue
    return False


def models_ok(ports: tuple[int, ...] = HF_PORTS, *, host: str = "127.0.0.1", timeout: float = 2.0) -> bool:
    """Both TP4 instances must be healthy for the 4+4 launch card to report online."""
    return bool(ports) and all(probe_instance_health(host, p, timeout=timeout) for p in ports)


def expected_server(pid: int) -> bool:
    """Identify whether a live PID belongs to our HyperFlare 4+4 orchestrator or flare runtime."""
    try:
        proc = Path(f"/proc/{pid}")
        if proc.stat().st_uid != os.getuid():
            return False
        cmd = (proc / "cmdline").read_bytes()
        return b"start-hyperflare-4x2.sh" in cmd or b"/bin/flare" in cmd or b"flare\x00run" in cmd
    except OSError:
        return False


def _match_backend_cmdline(cmd: bytes, backend_id: str) -> bool:
    if is_hf_model(backend_id):
        return b"start-hyperflare-4x2.sh" in cmd or b"/bin/flare" in cmd or b"flare\x00run" in cmd
    if is_tp8_model(backend_id):
        return (
            b"start-tp8-fp4-card.sh" in cmd
            or b"start-sglang-plan.sh" in cmd
            or b"sglang.launch_server" in cmd
            or b"sglang::" in cmd
        )
    return False


def find_backend_pids(backend_id: str, *, proc_root: Path = Path("/proc"), uid: int | None = None) -> list[int]:
    """Scan /proc for current-user PIDs belonging to the given backend card."""
    if not proc_root.is_dir():
        return []
    my_uid = os.getuid() if uid is None and hasattr(os, "getuid") else uid
    my_pid = os.getpid()
    found: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        try:
            if my_uid is not None and entry.stat().st_uid != my_uid:
                continue
            cmd = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if _match_backend_cmdline(cmd, backend_id):
            found.append(pid)
    return sorted(found)


def port_listening(host: str, port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def wait_ports_closed(ports: tuple[int, ...], *, host: str = "127.0.0.1", timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(port_listening(host, p) for p in ports):
            return True
        time.sleep(0.5)
    return not any(port_listening(host, p) for p in ports)


def stop_other_backend(
    starting_model_id: str,
    *,
    host: str = "127.0.0.1",
    grace_s: float = 30.0,
    kill_fn=os.kill,
    find_pids_fn=find_backend_pids,
    wait_ports_fn=wait_ports_closed,
) -> tuple[bool, list[int]]:
    """Mutual-exclusion safeguard: stop the peer card's processes & verify its ports are closed.

    Starting `ds41-hf-4x2` stops any lingering `ds41-86kd` (TP8+DP8, :30000).
    Starting `ds41-86kd` stops any lingering `ds41-hf-4x2` (HyperFlare 4+4, :30001/:30002).
    """
    other_id = "ds41-86kd" if is_hf_model(starting_model_id) else HF_MODEL_ID
    other_ports = (30000,) if is_tp8_model(other_id) else HF_PORTS

    pids = list(find_pids_fn(other_id))
    stopped: list[int] = []
    for pid in pids:
        try:
            kill_fn(pid, signal.SIGTERM)
            stopped.append(pid)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        remaining = list(find_pids_fn(other_id))
        if not remaining:
            break
        time.sleep(0.5)

    remaining = list(find_pids_fn(other_id))
    if remaining:
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        for pid in remaining:
            try:
                kill_fn(pid, sigkill)
                if pid not in stopped:
                    stopped.append(pid)
            except ProcessLookupError:
                pass
        time.sleep(1.0)

    still_alive = list(find_pids_fn(other_id))
    ports_ok = wait_ports_fn(other_ports, host=host, timeout=min(30.0, grace_s))
    return (len(still_alive) == 0 and ports_ok), stopped


def progress_from_log(log_text: str) -> tuple[str, str, int]:
    """Derive simple loading progress from orchestrator & Flare logs."""
    if not log_text:
        return "starting", "正在拉起 4+4 双实例…", 5
    if "mem_guard OK" in log_text and "launched PID_A" not in log_text:
        return "mem_guard", "NUMA 内存护栏校验通过，启动中…", 15
    if "launched PID_A" in log_text:
        return "loading", "双实例并行加载权重与 CUDA Graph…", 55
    return "starting", "正在初始化 HyperFlare 4+4…", 20
