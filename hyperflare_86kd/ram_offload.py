"""NUMA-local RAM KV offload planner and mem_guard validator for TF500 (2xTP4).

Design principles inherited from XTier's NVMe KV offload plan:
  1. Restart-clean policy: RAM-only MemoryStore (no stale persistent disk state).
  2. Strict per-NUMA mem_guard headroom: refuse launch if planned resident RAM
     (Engram + prefix-cache-memory + runtime staging) leaves less than
     `min_free_gib` per socket.
  3. Zero cross-UPI memory traffic: bind Instance 0 to NUMA 0 (GPUs 0-3) and
     Instance 1 to NUMA 1 (GPUs 4-7) using `numactl --cpunodebind --membind`.
  4. Zero upstream runtime forks: emit standard upstream `flare run` flags
     relying on Helios PR #628 (Copy Engine gating), #661/#681 (balanced
     anti-stall prefill chunking), and #665 (scan-resistant prefix eviction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# DeepSeek-V4.1-Flash-1017 exact KV geometry (verified from deepseek41/pool.py):
# 4 source layers: L2/L8/L14 (ratio 2 -> 64 rec/page) + L20 (ratio 1 -> 128 rec/page)
# Each record = 288 B (4-bit compressed latent) + 68 B (MXFP4 indexer) = 356 B
# One 128-token logical page = 320 * 356 = 113,920 bytes -> 890 bytes/token/rank.
BYTES_PER_KV_TOKEN_PER_RANK = 890
PAGE_TOKENS = 128
PAGE_BYTES_PER_RANK = 113_920
ENGRAM_RAM_GIB = 188.8
ENGRAM_DISK_CACHE_GIB = 4.0
PROCESS_OVERHEAD_GIB = 28.0  # Rust Helios runtime + pinned staging + OS buffers per instance
GPU_CODEC_WORKSPACE_MIB = 32  # DeepSeek-V4.1 TP4 GpuRankCodec workspace per GPU

CompressionMode = Literal["gpu", "cpu", "off"]
EngramStorageMode = Literal["ram", "disk"]
SchedulerPolicy = Literal["balanced", "throughput"]
NumaMemPolicy = Literal["membind", "interleave", "preferred", "none"]


@dataclass(frozen=True)
class InstanceBudget:
    instance_id: int
    numa_node: int | str
    gpus: str
    port: int
    socket_ram_gib: float
    engram_storage: EngramStorageMode
    prefix_cache_memory_gib: int
    lossless_kv_compression: CompressionMode
    max_concurrency: int
    scheduler_policy: SchedulerPolicy = "balanced"
    mtp_draft_tokens: int = 7
    mtp_token_budget: int = 80
    mtp_alpha: float = 1.0
    gpu_memory_reserve_gib: float = 0.5
    prefix_cache_background_batch_mib: int = 16
    min_socket_headroom_gib: float = 64.0
    numa_mem_policy: NumaMemPolicy = "membind"
    tp_size: int = 4
    max_concurrency_limit: int = 32
    process_overhead_gib: float = PROCESS_OVERHEAD_GIB
    kv_cache_extend: str | None = None

    @property
    def planned_ram_gib(self) -> float:
        engram = ENGRAM_RAM_GIB if self.engram_storage == "ram" else ENGRAM_DISK_CACHE_GIB
        return round(engram + float(self.prefix_cache_memory_gib) + float(self.process_overhead_gib), 2)

    @property
    def projected_free_ram_gib(self) -> float:
        return round(self.socket_ram_gib - self.planned_ram_gib, 2)

    @property
    def estimated_ram_kv_tokens_raw(self) -> int:
        """Conservative uncompressed capacity assuming `tp_size` replicated rank copies in MemoryStore."""
        if self.prefix_cache_memory_gib <= 0:
            return 0
        per_rank_bytes = (self.prefix_cache_memory_gib * (1024**3)) // max(1, int(self.tp_size))
        return per_rank_bytes // BYTES_PER_KV_TOKEN_PER_RANK

    def validate(self) -> None:
        if self.max_concurrency < 1 or self.max_concurrency > self.max_concurrency_limit:
            raise ValueError(
                f"per-instance max_concurrency must be in 1..{self.max_concurrency_limit}, got {self.max_concurrency}"
            )
        if self.prefix_cache_memory_gib < 0:
            raise ValueError("prefix_cache_memory_gib must be nonnegative")
        if self.lossless_kv_compression != "off" and self.prefix_cache_memory_gib == 0:
            raise ValueError("lossless_kv_compression requires prefix_cache_memory_gib > 0")
        if self.kv_cache_extend is not None:
            mode = self.kv_cache_extend.strip()
            if mode and mode.lower() not in ("off", "auto", "ram"):
                suffix = mode[-1].lower()
                num_part = mode[:-1] if suffix in ("k", "m") else mode
                if not num_part.isdigit() or int(num_part) <= 0:
                    raise ValueError(
                        f"kv_cache_extend must be off, auto, ram, or a positive token count (e.g. 512k, 48M), got {self.kv_cache_extend!r}"
                    )
        if self.projected_free_ram_gib < self.min_socket_headroom_gib:
            raise ValueError(
                f"NUMA {self.numa_node} mem_guard violation: planned={self.planned_ram_gib} GiB "
                f"on {self.socket_ram_gib} GiB socket leaves only {self.projected_free_ram_gib} GiB "
                f"< min headroom {self.min_socket_headroom_gib} GiB. "
                f"Reduce --prefix-cache-memory or switch Engram storage to disk."
            )

    def flare_args(
        self,
        core_path: str,
        *,
        host: str = "127.0.0.1",
        served_model_name: str = "DeepSeek-V4.1-Flash-1017",
        bypass_performance_check: bool = True,
    ) -> list[str]:
        self.validate()
        reserve_mib = max(256, int(round(float(self.gpu_memory_reserve_gib) * 1024)))
        reserve_arg = f"-{reserve_mib // 1024}G" if reserve_mib % 1024 == 0 else f"-{reserve_mib}M"
        args = [
            "run",
            core_path,
            "--gpus",
            self.gpus,
            "--host",
            host,
            "--port",
            str(self.port),
            "--no-advertise",
            "--max-concurrency",
            str(self.max_concurrency),
            "--mtp-draft-tokens",
            str(self.mtp_draft_tokens),
            "--mtp-adaptive-verification",
            "--mtp-max-verification-token-budget",
            str(self.mtp_token_budget),
            "--mtp-adaptive-verification-alpha",
            f"{self.mtp_alpha:g}",
            "--scheduler-policy",
            self.scheduler_policy,
            "--embedding-table-storage",
            self.engram_storage,
            "--kv-cache-limit",
            "memory",
            "--memory-limit",
            reserve_arg,
        ]
        if self.kv_cache_extend and self.kv_cache_extend.strip():
            args.extend(["--kv-cache-extend", self.kv_cache_extend.strip()])
        if served_model_name:
            args.extend(["--served-model-name", served_model_name])
        if bypass_performance_check:
            args.append("--bypass-performance-check")
        if self.prefix_cache_memory_gib > 0:
            args.extend(["--prefix-cache-memory", f"{self.prefix_cache_memory_gib}G"])
            if self.prefix_cache_background_batch_mib > 0:
                args.extend([
                    "--prefix-cache-background-batch-bytes",
                    f"{self.prefix_cache_background_batch_mib}M",
                ])
            if self.lossless_kv_compression != "off":
                args.extend(["--lossless-kv-compression", self.lossless_kv_compression])
        return args

    def numactl_prefix(self) -> list[str]:
        node_str = str(self.numa_node).strip().lower()
        if self.numa_mem_policy == "none" or not node_str or node_str in ("none", "off", "-1"):
            return []
        if self.numa_mem_policy == "interleave":
            mem_flag = f"--interleave={node_str}"
        elif self.numa_mem_policy == "preferred":
            # numactl --preferred-many accepts comma lists (AMD NPS2/NPS4); single node uses --preferred
            mem_flag = f"--preferred-many={node_str}" if "," in node_str else f"--preferred={node_str}"
        else:
            mem_flag = f"--membind={node_str}"
        return [
            "numactl",
            f"--cpunodebind={node_str}",
            mem_flag,
        ]


def build_tf500_pair(
    *,
    per_instance_concurrency: int = 16,
    engram_storage: EngramStorageMode = "ram",
    prefix_cache_memory_gib: int = 200,
    lossless_kv_compression: CompressionMode = "cpu",
    scheduler_policy: SchedulerPolicy = "balanced",
    mtp_draft_tokens: int = 7,
    mtp_token_budget: int = 80,
    mtp_alpha: float = 1.0,
    gpu_memory_reserve_gib: float = 0.5,
    prefix_cache_background_batch_mib: int = 16,
    socket_ram_gib: float = 512.0,
    min_socket_headroom_gib: float = 64.0,
    port_a: int = 30001,
    port_b: int = 30002,
    gpus_a: str = "0,1,2,3",
    gpus_b: str = "4,5,6,7",
    numa_a: int | str = 0,
    numa_b: int | str = 1,
    numa_mem_policy: NumaMemPolicy = "membind",
) -> tuple[InstanceBudget, InstanceBudget]:
    """Build and validate a symmetric 4+4 (2xTP4) instance pair.

    Defaults match dual-socket Intel tf500 (NUMA 0/1, GPUs 0-3 / 4-7, 512 GiB/socket).
    For AMD EPYC NPS4 dual-socket hosts, pass e.g. numa_a="0,1,2,3", numa_b="4,5,6,7",
    numa_mem_policy="interleave" (or switch BIOS to NPS1). For single-socket hosts,
    pass numa_a="0", numa_b="0" (or numa_mem_policy="none") and match GPUs to PCIe switches.
    """
    inst_a = InstanceBudget(
        instance_id=0,
        numa_node=numa_a,
        gpus=gpus_a,
        port=port_a,
        socket_ram_gib=socket_ram_gib,
        engram_storage=engram_storage,
        prefix_cache_memory_gib=prefix_cache_memory_gib,
        lossless_kv_compression=lossless_kv_compression,
        max_concurrency=per_instance_concurrency,
        scheduler_policy=scheduler_policy,
        mtp_draft_tokens=mtp_draft_tokens,
        mtp_token_budget=mtp_token_budget,
        mtp_alpha=mtp_alpha,
        gpu_memory_reserve_gib=gpu_memory_reserve_gib,
        prefix_cache_background_batch_mib=prefix_cache_background_batch_mib,
        min_socket_headroom_gib=min_socket_headroom_gib,
        numa_mem_policy=numa_mem_policy,
    )
    inst_b = InstanceBudget(
        instance_id=1,
        numa_node=numa_b,
        gpus=gpus_b,
        port=port_b,
        socket_ram_gib=socket_ram_gib,
        engram_storage=engram_storage,
        prefix_cache_memory_gib=prefix_cache_memory_gib,
        lossless_kv_compression=lossless_kv_compression,
        max_concurrency=per_instance_concurrency,
        scheduler_policy=scheduler_policy,
        mtp_draft_tokens=mtp_draft_tokens,
        mtp_token_budget=mtp_token_budget,
        mtp_alpha=mtp_alpha,
        gpu_memory_reserve_gib=gpu_memory_reserve_gib,
        prefix_cache_background_batch_mib=prefix_cache_background_batch_mib,
        min_socket_headroom_gib=min_socket_headroom_gib,
        numa_mem_policy=numa_mem_policy,
    )
    inst_a.validate()
    inst_b.validate()
    return inst_a, inst_b


def summarize_pair(inst_a: InstanceBudget, inst_b: InstanceBudget) -> dict:
    return {
        "total_concurrency": inst_a.max_concurrency + inst_b.max_concurrency,
        "total_planned_ram_gib": round(inst_a.planned_ram_gib + inst_b.planned_ram_gib, 2),
        "total_projected_free_ram_gib": round(
            inst_a.projected_free_ram_gib + inst_b.projected_free_ram_gib, 2
        ),
        "estimated_ram_kv_tokens_raw_total": (
            inst_a.estimated_ram_kv_tokens_raw + inst_b.estimated_ram_kv_tokens_raw
        ),
        "instances": [
            {
                "id": inst.instance_id,
                "numa_node": inst.numa_node,
                "gpus": inst.gpus,
                "port": inst.port,
                "planned_ram_gib": inst.planned_ram_gib,
                "projected_free_ram_gib": inst.projected_free_ram_gib,
                "ram_kv_tokens_raw": inst.estimated_ram_kv_tokens_raw,
            }
            for inst in (inst_a, inst_b)
        ],
    }


def build_tp8_instance(
    *,
    max_concurrency: int = 32,
    max_concurrency_limit: int = 64,
    engram_storage: EngramStorageMode = "ram",
    prefix_cache_memory_gib: int = 640,
    lossless_kv_compression: CompressionMode = "cpu",
    scheduler_policy: SchedulerPolicy = "balanced",
    mtp_draft_tokens: int = 7,
    mtp_token_budget: int = 160,
    mtp_alpha: float = 1.0,
    gpu_memory_reserve_gib: float = 1.25,
    prefix_cache_background_batch_mib: int = 16,
    host_ram_gib: float = 2048.0,
    min_host_headroom_gib: float = 256.0,
    port: int = 30000,
    gpus: str = "0,1,2,3,4,5,6,7",
    numa_nodes: int | str = "0,1",
    numa_mem_policy: NumaMemPolicy = "interleave",
    process_overhead_gib: float = 48.0,
    kv_cache_extend: str | None = None,
) -> InstanceBudget:
    """Build and validate a single-instance TP8 budget (e.g., 8x RTX PRO 5000 72GB + 2.2 TiB DDR5).

    Uses 1x Engram table in RAM (188.8 GiB) and accounts for 8 replicated rank copies in MemoryStore.
    """
    inst = InstanceBudget(
        instance_id=0,
        numa_node=numa_nodes,
        gpus=gpus,
        port=port,
        socket_ram_gib=host_ram_gib,
        engram_storage=engram_storage,
        prefix_cache_memory_gib=prefix_cache_memory_gib,
        lossless_kv_compression=lossless_kv_compression,
        max_concurrency=max_concurrency,
        scheduler_policy=scheduler_policy,
        mtp_draft_tokens=mtp_draft_tokens,
        mtp_token_budget=mtp_token_budget,
        mtp_alpha=mtp_alpha,
        gpu_memory_reserve_gib=gpu_memory_reserve_gib,
        prefix_cache_background_batch_mib=prefix_cache_background_batch_mib,
        min_socket_headroom_gib=min_host_headroom_gib,
        numa_mem_policy=numa_mem_policy,
        tp_size=8,
        max_concurrency_limit=max_concurrency_limit,
        process_overhead_gib=process_overhead_gib,
        kv_cache_extend=kv_cache_extend,
    )
    inst.validate()
    return inst


def summarize_tp8(inst: InstanceBudget) -> dict:
    return {
        "tp_size": inst.tp_size,
        "total_concurrency": inst.max_concurrency,
        "total_planned_ram_gib": inst.planned_ram_gib,
        "total_projected_free_ram_gib": inst.projected_free_ram_gib,
        "estimated_ram_kv_tokens_raw": inst.estimated_ram_kv_tokens_raw,
        "gpus": inst.gpus,
        "port": inst.port,
        "numa_node": inst.numa_node,
        "numa_mem_policy": inst.numa_mem_policy,
        "kv_cache_extend": inst.kv_cache_extend,
    }
