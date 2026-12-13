"""Offline unit tests for 84GB custom recipe contract and NUMA mem_guard planner."""

import math
import pytest

from hyperflare_86kd.recipe import (
    CHECKPOINT_ALIAS,
    DEFAULT_EXPORT_SPEC,
    SERVED_MODEL_NAME,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
)
from hyperflare_86kd.ram_offload import (
    BYTES_PER_KV_TOKEN_PER_RANK,
    PAGE_BYTES_PER_RANK,
    PAGE_TOKENS,
    build_tf500_pair,
    summarize_pair,
)


def test_kv_geometry_matches_deepseek41_pool_spec():
    # L2/L8/L14 (ratio 2 -> 64 rec) + L20 (ratio 1 -> 128 rec) = 320 records * (288 + 68) B
    assert PAGE_TOKENS == 128
    assert PAGE_BYTES_PER_RANK == 320 * (288 + 68) == 113_920
    assert PAGE_BYTES_PER_RANK // PAGE_TOKENS == BYTES_PER_KV_TOKEN_PER_RANK == 890


def test_84g_recipe_spec_preserves_vision_dspark_and_unlocks_temp0():
    assert CHECKPOINT_ALIAS == "deepseek-v4.1-flash-86kd"
    assert SERVED_MODEL_NAME == "DeepSeek-V4.1-Flash-1017"
    assert DEFAULT_EXPORT_SPEC["vision"] is True
    assert DEFAULT_EXPORT_SPEC["image_concurrency"] == 4
    assert DEFAULT_EXPORT_SPEC["mtp_draft_tokens"] == 7
    assert DEFAULT_EXPORT_SPEC["max_concurrency"] == 16  # 16 * 2 = 32 total
    assert DEFAULT_EXPORT_SPEC["row_shard_prefill"] is True
    assert DEFAULT_EXPORT_SPEC["row_shard_attention"] is False  # saves 2.32 GiB/GPU
    assert DEFAULT_EXPORT_SPEC["packed_prefill"] is True
    assert DEFAULT_EXPORT_SPEC["expert_scale_compression"] == "csf"
    # Strictly positive bound required by HyperFlare SamplingDefaults (>= 2^-126)
    assert TEMPERATURE_MIN >= float.fromhex("0x1p-126")
    assert TEMPERATURE_MIN <= 1e-5  # functionally greedy when client sends temperature=0.0
    assert TEMPERATURE_MAX >= 1.0


def test_tf500_default_pair_passes_numa_mem_guard():
    inst_a, inst_b = build_tf500_pair()
    summary = summarize_pair(inst_a, inst_b)
    assert summary["total_concurrency"] == 32
    assert inst_a.numa_node == 0 and inst_a.gpus == "0,1,2,3" and inst_a.port == 30001
    assert inst_b.numa_node == 1 and inst_b.gpus == "4,5,6,7" and inst_b.port == 30002
    # Each 512 GiB socket retains >= 64 GiB headroom with Engram=RAM (188.8G) + 200G KV cache
    assert inst_a.projected_free_ram_gib >= 90.0
    assert inst_b.projected_free_ram_gib >= 90.0
    # Conservative raw (uncompressed) RAM KV tokens across both instances >= 120M
    assert summary["estimated_ram_kv_tokens_raw_total"] >= 120_000_000

    args_a = inst_a.flare_args("/data/hyperflare/cores/ds41-86kd-tp4.safetensors")
    assert "--prefix-cache-memory" in args_a
    assert "200G" in args_a
    assert "--prefix-cache-background-batch-bytes" in args_a
    assert "16M" in args_a
    assert "--lossless-kv-compression" in args_a and "cpu" in args_a
    assert "--mtp-max-verification-token-budget" in args_a and "80" in args_a
    assert "--mtp-adaptive-verification-alpha" in args_a and "1" in args_a
    assert "--memory-limit" in args_a and "-512M" in args_a
    args_off = build_tf500_pair(lossless_kv_compression="off")[0].flare_args("/data/hyperflare/cores/ds41-86kd-tp4.safetensors")
    assert "--lossless-kv-compression" not in args_off
    args_gpu = build_tf500_pair(lossless_kv_compression="gpu")[0].flare_args("/data/hyperflare/cores/ds41-86kd-tp4.safetensors")
    assert "--lossless-kv-compression" in args_gpu and "gpu" in args_gpu
    assert "--scheduler-policy" in args_a
    assert "balanced" in args_a
    assert "--bypass-performance-check" in args_a
    assert "--no-advertise" in args_a
    assert "--served-model-name" in args_a
    assert "DeepSeek-V4.1-Flash-1017" in args_a
    assert inst_a.numactl_prefix() == ["numactl", "--cpunodebind=0", "--membind=0"]
    assert inst_b.numactl_prefix() == ["numactl", "--cpunodebind=1", "--membind=1"]


def test_mem_guard_rejects_oversubscribed_ram_with_engram_in_ram():
    # 188.8G Engram + 320G prefix cache + 28G runtime = 536.8G > 512G socket -> MUST FAIL
    with pytest.raises(ValueError, match="mem_guard violation"):
        build_tf500_pair(engram_storage="ram", prefix_cache_memory_gib=320)


def test_mem_guard_allows_320g_prefix_cache_when_engram_on_disk():
    inst_a, inst_b = build_tf500_pair(engram_storage="disk", prefix_cache_memory_gib=320)
    assert inst_a.projected_free_ram_gib >= 150.0
    assert inst_b.projected_free_ram_gib >= 150.0


def test_compression_requires_positive_prefix_cache():
    with pytest.raises(ValueError, match="requires prefix_cache_memory_gib > 0"):
        build_tf500_pair(prefix_cache_memory_gib=0, lossless_kv_compression="gpu")
    inst_a, _ = build_tf500_pair(prefix_cache_memory_gib=0, lossless_kv_compression="off")
    args = inst_a.flare_args("/tmp/core.safetensors")
    assert "--prefix-cache-memory" not in args
    assert "--lossless-kv-compression" not in args


def test_amd_epyc_nps4_interleave_and_single_socket_none_policies():
    # Dual-socket AMD EPYC NPS4 (4 NUMA nodes per socket) with interleave & custom GPU groups
    inst_a, inst_b = build_tf500_pair(
        gpus_a="0,2,4,6",
        gpus_b="1,3,5,7",
        numa_a="0,1,2,3",
        numa_b="4,5,6,7",
        numa_mem_policy="interleave",
        socket_ram_gib=512.0,
    )
    assert inst_a.numactl_prefix() == ["numactl", "--cpunodebind=0,1,2,3", "--interleave=0,1,2,3"]
    assert inst_b.numactl_prefix() == ["numactl", "--cpunodebind=4,5,6,7", "--interleave=4,5,6,7"]
    assert inst_a.gpus == "0,2,4,6" and inst_b.gpus == "1,3,5,7"

    # Single-socket / 512 GiB RAM host (256 GiB per instance) with Engram on disk and numactl disabled
    s_a, s_b = build_tf500_pair(
        socket_ram_gib=256.0,
        engram_storage="disk",
        prefix_cache_memory_gib=128,
        numa_a="none",
        numa_b="none",
        numa_mem_policy="none",
    )
    assert s_a.numactl_prefix() == []
    assert s_b.numactl_prefix() == []
    assert s_a.projected_free_ram_gib >= 90.0
