"""Custom external HyperFlare TP8 recipe for DeepSeek-V4.1-Flash-1214 on 8x72GB+ SM120 GPUs.

Strictly additive alongside the existing 4+4 (`deepseek41_86kd`) recipe:
  - Single-instance TP8 (`--gpus 0,1,2,3,4,5,6,7`), 1x Engram table in host RAM (188.8 GiB)
  - Requires the TP8 `288 -> 320` (`n64_repack`) zero-padding patch on `hyperflare-recipes`
    (zero impact on TP4 `local == 576`), cutting per-GPU MoE weights by ~7.5 GiB vs `384`
  - Unlocks full native prefill/vision knobs sacrificed on 84GB 4+4:
      * `--row-shard-prefill` + `--row-shard-attention` ON (+11-12% cold prefill)
      * `--prefill-chunk-size 16384` (native)
      * `--image-concurrency 8` (full Vision)
      * `--max-concurrency 32` (limit 64), DSpark 7-draft (`token_capacity=256`, `graph_budget=96`)
      * `temperature` range `[1e-6, 1.5]` unlocked for deterministic `temperature=0.0` requests
"""

from __future__ import annotations

from dataclasses import replace

from .recipe import (
    REPETITION_PENALTY_MAX,
    REPETITION_PENALTY_MIN,
    TEMPERATURE_MAX,
    TEMPERATURE_MIN,
)

TP8_RECIPE_NAME = "deepseek41_tp8"
TP8_CHECKPOINT_ALIAS = "deepseek-v4.1-flash-1214-tp8"
TP8_SERVED_MODEL_NAME = "DeepSeek-V4.1-Flash-1214"
TP8_UPSTREAM_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

DEFAULT_TP8_EXPORT_SPEC = {
    "alias": TP8_CHECKPOINT_ALIAS,
    "served_model_name": TP8_SERVED_MODEL_NAME,
    "tp_size": 8,
    "max_concurrency": 32,
    "max_concurrency_limit": 64,
    "image_concurrency": 8,
    "prefill_chunk_size": 16384,
    "mtp_draft_tokens": 7,
    "speculative_token_capacity": 256,
    "speculative_graph_budget": 96,
    "expert_scale_compression": "csf",
    "mla_compute_mode": "bf16",
    "draft_head_quantization": "nvfp4",
    "markov_head_quantization": "fp8",
    "vocabulary_parallel_sampling": True,
    "row_shard_prefill": True,
    "row_shard_attention": True,
    "packed_prefill": True,
    "vision": True,
    "temperature_range": (TEMPERATURE_MIN, TEMPERATURE_MAX),
    "repetition_penalty_range": (REPETITION_PENALTY_MIN, REPETITION_PENALTY_MAX),
}


def _extend_rank_table(table, *, world: int = 8):
    from types import MappingProxyType

    if world in table:
        return table
    ref = table.get(6) or table.get(4) or next(iter(table.values()))
    merged = dict(table)
    merged[world] = ref
    return MappingProxyType(merged)


def build_tp8_recipe():
    """Construct the live TP8 `ignition.declaration.Recipe` wrapping upstream deepseek41."""
    from ignition.declaration import SamplingDefaults, SamplingRange
    from ignition.parameters import SpeculationParameters, VisionParameters
    from hyperflare_recipes.parameters import (
        DraftQuantizationParameters,
        ExpertScaleCompressionParameters,
    )
    from hyperflare_recipes.recipes.deepseek41.recipe import (
        DeepSeek41Parameters,
        RECIPE as UPSTREAM_RECIPE,
    )

    base_ckpt = UPSTREAM_RECIPE.checkpoints[0]
    ckpt_tp8 = replace(
        base_ckpt,
        alias=TP8_CHECKPOINT_ALIAS,
        served_model_name=TP8_SERVED_MODEL_NAME,
    )

    sampling = SamplingDefaults(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        ranges={
            "temperature": SamplingRange(TEMPERATURE_MIN, TEMPERATURE_MAX),
            "repetition_penalty": SamplingRange(REPETITION_PENALTY_MIN, REPETITION_PENALTY_MAX),
        },
    )

    vp_worlds = tuple(sorted({*DeepSeek41Parameters.vocabulary_parallel_world_sizes, 8}))
    rs_worlds = tuple(sorted({*DeepSeek41Parameters.row_shard_prefill_world_sizes, 8}))

    params = DeepSeek41Parameters(
        max_concurrency=DEFAULT_TP8_EXPORT_SPEC["max_concurrency"],
        max_concurrency_limit=DEFAULT_TP8_EXPORT_SPEC["max_concurrency_limit"],
        prefill_chunk=DEFAULT_TP8_EXPORT_SPEC["prefill_chunk_size"],
        expert_scale_compression=ExpertScaleCompressionParameters(encoding="csf"),
        draft_quantization=DraftQuantizationParameters(
            draft_head_quantization="nvfp4",
            markov_head_quantization="fp8",
            draft_head_choices=("nvfp4", "mxfp8"),
            draft_body_choices=("mxfp8",),
            markov_head_choices=("nvfp4", "fp8"),
        ),
        mla_compute_mode="bf16",
        vocabulary_parallel_sampling=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_world_sizes=vp_worlds,
        row_shard_prefill_world_sizes=rs_worlds,
        speculation=SpeculationParameters(
            draft_tokens=DEFAULT_TP8_EXPORT_SPEC["mtp_draft_tokens"],
            max_draft_tokens=DEFAULT_TP8_EXPORT_SPEC["mtp_draft_tokens"],
            token_capacity=DEFAULT_TP8_EXPORT_SPEC["speculative_token_capacity"],
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=DEFAULT_TP8_EXPORT_SPEC["speculative_graph_budget"],
        ),
        vision=VisionParameters(),
        prompt_logprobs=UPSTREAM_RECIPE.parameters.prompt_logprobs,
    )

    spec_methods = getattr(UPSTREAM_RECIPE, "speculative_methods", None)
    extra_kw = {}
    if spec_methods:
        from types import MappingProxyType

        updated_spec = {}
        for k, m in spec_methods.items():
            if hasattr(m, "ranks") and 8 not in m.ranks:
                updated_spec[k] = replace(m, ranks=_extend_rank_table(m.ranks, world=8))
            else:
                updated_spec[k] = m
        extra_kw["speculative_methods"] = MappingProxyType(updated_spec)

    return replace(
        UPSTREAM_RECIPE,
        name=TP8_RECIPE_NAME,
        served_model_name=TP8_SERVED_MODEL_NAME,
        sampling_defaults=sampling,
        checkpoints=(ckpt_tp8,),
        parameters=params,
        max_images=DEFAULT_TP8_EXPORT_SPEC["image_concurrency"],
        ranks=_extend_rank_table(UPSTREAM_RECIPE.ranks, world=8),
        plain_ranks=_extend_rank_table(UPSTREAM_RECIPE.plain_ranks, world=8),
        **extra_kw,
    )


def tp8_recipes():
    return (build_tp8_recipe(),)
