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
HF_PORT_A = 30001
HF_PORT_B = 30002
HF_PORTS = (HF_PORT_A, HF_PORT_B)
DEFAULT_CORE_CUSTOM = "/data/hyperflare/cores/ds41-86kd-tp4.safetensors"
DEFAULT_CORE_GB202 = "/data/hyperflare/packages/gb202-tp4/model.safetensors"

HF_MODEL = {
    "id": HF_MODEL_ID,
    "order": 20,
    "name": "DeepSeek V4.1 Flash 1017 · 极速模式 (4+4)",
    "code": "HyperFlare · 2×TP4 · 32并发 · Vision + 内存KV",
    "port": HF_PORT_A,
    "ports": list(HF_PORTS),
    "served": "DeepSeek-V4.1-Flash-1017",
    "spec": "DSpark 7-draft",
    "arch": "2×TP4 (NUMA0 GPU0-3 + NUMA1 GPU4-7) · Rust Helios · FP4 主KV + RAM 卸载",
    "hardware": "RTX PRO 6000D × 8 · tf500 (0 跨 UPI)",
    "ready_timeout": 1800,
    "bench": {
        "kind": "text",
        "dec": "预计 380–460 (C=1) · ~2.4k (C=8) · 32c 极速",
        "pre": "预计 40k–50k (单实例) · 80k–100k (双实例)",
        "title": (
            "HyperFlare 4+4 双实例极速模式（保留 Vision + DSpark 7-draft，关闭 row-shard-attention 省 2.32 GiB/卡）："
            "双路 NUMA 物理隔离（0 跨 UPI 通信），插会话抗卡顿（#661/#681 小块穿插），"
            "GPU 主 KV ~21–23M + 双路 NUMA 本地 RAM 卸载（200G×2 + GPU rANS 无损压缩 ≈ 150M+ 热前缀）。"
            "如需 64 并发 512K–1M 同时在飞，可一键切回 TP8+DP8 卡片。"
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
                ["200", "200 GiB/槽（共 400G · 等效 150M+ · 推荐）"],
                ["128", "128 GiB/槽（共 256G · 高余量）"],
                ["320", "320 GiB/槽（仅限 Engram=disk）"],
                ["0", "关（仅 GPU KV 池）"],
            ],
        },
        {
            "key": "kv_compression",
            "label": "内存 KV 无损压缩",
            "default": "off",
            "choices": [
                ["off", "关（原始字节 · 零延迟推荐，400G≈90M tokens）"],
                ["cpu", "CPU Zstd 压缩（需含 codec 核心）"],
                ["gpu", "GPU rANS 无损压缩（需含 GPU codec 核心）"],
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
            "key": "core_path",
            "label": "Runtime Core 包",
            "default": DEFAULT_CORE_CUSTOM,
            "choices": [
                [DEFAULT_CORE_CUSTOM, "84G 6000D 定制版（保留 Vision + T→0 + 大 KV）"],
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
            "text": "双路 NUMA 物理隔离：GPU 0–3 绑定 NUMA 0，GPU 4–7 绑定 NUMA 1，0 跨 UPI 通信；保留 Vision（整机 8 路图像）与 DSpark 7-draft，启动前自动校验每槽 mem_guard 红线（硬留 ≥64 GiB/槽，重启清零）。",
        },
        {
            "when": {},
            "text": "与原「TP8 + DP8（64 并发 / 108M KV）」卡片并存，可随时在启动台一键互切（自动释放全部 8 卡显存后再拉起目标模式，:8000 网关自动无缝切流）。",
        },
    ],
}


def build(options: dict, port: int = HF_PORT_A, *, host: str = "127.0.0.1") -> tuple[dict, list[str]]:
    """Validate NUMA mem_guard and build env + command for start-hyperflare-4x2.sh."""
    per_inst = int(options.get("per_inst_concurrency", "16"))
    engram = str(options.get("engram_storage", "ram"))
    prefix_gib = int(options.get("prefix_cache_gib", "200"))
    compression = str(options.get("kv_compression", "off"))
    if prefix_gib == 0:
        compression = "off"
    policy = str(options.get("scheduler_policy", "balanced"))
    mtp_drafts = int(options.get("mtp_drafts", "7"))
    core_path = str(options.get("core_path", DEFAULT_CORE_CUSTOM))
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
        "KV_COMPRESSION": compression,
        "SCHEDULER_POLICY": policy,
        "MTP_DRAFTS": str(mtp_drafts),
        "MTP_TOKEN_BUDGET": "128",
        "CORE_PATH": core_path,
    }
    return env, ["/bin/bash", str(script_path)]


def tags(options: dict) -> list[str]:
    per_inst = int(options.get("per_inst_concurrency", "16"))
    res = [
        "HyperFlare",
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
        comp = options.get("kv_compression", "off")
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
    if backend_id == HF_MODEL_ID:
        return b"start-hyperflare-4x2.sh" in cmd or b"/bin/flare" in cmd or b"flare\x00run" in cmd
    if backend_id == "ds41-86kd":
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
    other_id = "ds41-86kd" if starting_model_id == HF_MODEL_ID else HF_MODEL_ID
    other_ports = (30000,) if other_id == "ds41-86kd" else HF_PORTS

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
