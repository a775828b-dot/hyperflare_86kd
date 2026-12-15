"""Offline unit tests for additive TP8 recipe, mem_guard planner, and 4+4 isolation."""

import pytest

from hyperflare_86kd.ram_offload import (
    BYTES_PER_KV_TOKEN_PER_RANK,
    build_tf500_pair,
    build_tp8_instance,
    summarize_tp8,
)
from hyperflare_86kd.recipe import DEFAULT_EXPORT_SPEC
from hyperflare_86kd.recipe_tp8 import (
    DEFAULT_TP8_EXPORT_SPEC,
    TP8_CHECKPOINT_ALIAS,
    TP8_RECIPE_NAME,
    TP8_SERVED_MODEL_NAME,
)


def test_tp8_recipe_spec_unlocks_full_prefill_and_vision_without_altering_4x2():
    # TP8 unlocks native prefill/vision settings
    assert TP8_RECIPE_NAME == "deepseek41_tp8"
    assert TP8_CHECKPOINT_ALIAS == "deepseek-v4.1-flash-1214-tp8"
    assert TP8_SERVED_MODEL_NAME == "DeepSeek-V4.1-Flash-1214"
    assert DEFAULT_TP8_EXPORT_SPEC["tp_size"] == 8
    assert DEFAULT_TP8_EXPORT_SPEC["max_concurrency"] == 32
    assert DEFAULT_TP8_EXPORT_SPEC["image_concurrency"] == 8
    assert DEFAULT_TP8_EXPORT_SPEC["prefill_chunk_size"] == 16384
    assert DEFAULT_TP8_EXPORT_SPEC["row_shard_prefill"] is True
    assert DEFAULT_TP8_EXPORT_SPEC["row_shard_attention"] is True
    assert DEFAULT_TP8_EXPORT_SPEC["packed_prefill"] is True
    assert DEFAULT_TP8_EXPORT_SPEC["expert_scale_compression"] == "csf"
    assert DEFAULT_TP8_EXPORT_SPEC["mtp_draft_tokens"] == 7

    # Existing 4+4 (2xTP4) spec remains completely untouched
    assert DEFAULT_EXPORT_SPEC["max_concurrency"] == 16
    assert DEFAULT_EXPORT_SPEC["prefill_chunk_size"] == 4096
    assert DEFAULT_EXPORT_SPEC["row_shard_attention"] is False
    assert DEFAULT_EXPORT_SPEC["image_concurrency"] == 4


def test_tp8_ram_offload_mem_guard_for_2tb_host():
    inst = build_tp8_instance()
    summary = summarize_tp8(inst)
    assert summary["tp_size"] == 8
    assert summary["total_concurrency"] == 32
    assert inst.gpus == "0,1,2,3,4,5,6,7"
    assert inst.numactl_prefix() == ["numactl", "--cpunodebind=0,1", "--interleave=0,1"]
    # 188.8G Engram (1x) + 640G prefix cache + 48G overhead = 876.8G on 2048G host -> >1100G headroom
    assert inst.projected_free_ram_gib >= 1100.0
    # Raw (uncompressed) TP8 RAM KV tokens: 640 GiB / 8 / 890 B = ~96.5M tokens (~480M+ w/ ZKV1)
    expected_raw = ((640 * (1024**3)) // 8) // BYTES_PER_KV_TOKEN_PER_RANK
    assert summary["estimated_ram_kv_tokens_raw"] == expected_raw
    assert expected_raw >= 95_000_000

    args = inst.flare_args(
        "/data/hyperflare/cores/ds41-1214-tp8.safetensors",
        served_model_name=TP8_SERVED_MODEL_NAME,
    )
    assert "--gpus" in args and "0,1,2,3,4,5,6,7" in args
    assert "--max-concurrency" in args and "32" in args
    assert "--mtp-max-verification-token-budget" in args and "160" in args
    assert "--embedding-table-storage" in args and "ram" in args
    assert "--prefix-cache-memory" in args and "640G" in args
    assert "--lossless-kv-compression" in args and "cpu" in args
    assert "--memory-limit" in args and "-1280M" in args
    assert "--kv-cache-extend" not in args
    assert "--served-model-name" in args and "DeepSeek-V4.1-Flash-1214" in args


def test_tp8_mem_guard_allows_48_concurrency_and_rejects_ram_oversubscription():
    inst48 = build_tp8_instance(max_concurrency=48, prefix_cache_memory_gib=1400)
    assert inst48.max_concurrency == 48
    assert inst48.projected_free_ram_gib >= 400.0

    # Oversubscribing 1 TiB host with 900G prefix cache + 188.8G Engram must fail
    with pytest.raises(ValueError, match="mem_guard violation"):
        build_tp8_instance(host_ram_gib=1024.0, prefix_cache_memory_gib=900)

    # Confirm 4+4 default pair still validates identically (tp_size=4) and emits no --kv-cache-extend
    a, b = build_tf500_pair()
    assert a.tp_size == 4 and b.tp_size == 4
    assert "--kv-cache-extend" not in a.flare_args("/tmp/core.safetensors")

    # Optional upstream PR #970 two-tier CUDA VMM KV extension (e.g. 48M active KV)
    inst_vmm = build_tp8_instance(max_concurrency=48, kv_cache_extend="48M")
    vmm_args = inst_vmm.flare_args("/data/hyperflare/cores/ds41-1214-tp8.safetensors")
    assert "--kv-cache-extend" in vmm_args
    assert vmm_args[vmm_args.index("--kv-cache-extend") + 1] == "48M"
    with pytest.raises(ValueError, match="kv_cache_extend"):
        build_tp8_instance(kv_cache_extend="bogus")
