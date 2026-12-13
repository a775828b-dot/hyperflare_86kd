"""Custom external HyperFlare recipe for DeepSeek-V4.1-Flash-1017 on 84GB RTX PRO 6000D.

Zero upstream patches: wraps `hyperflare_recipes.recipes.deepseek41.recipe.RECIPE`
with 84GB-tuned defaults:
  - Vision retained (`VisionParameters()`, 4 image slots/instance = 8 across 4+4)
  - DSpark 7-draft retained (`token_capacity=128`, `graph_budget=64`)
  - Per-instance concurrency default `16` (2xTP4 = 32 total concurrency)
  - `--row-shard-prefill` enabled, `--row-shard-attention` OFF (saves 2.32 GiB/GPU -> +5.6M GPU KV)
  - `temperature` range `[1e-6, 1.5]` unlocked so client `temperature=0.0` requests (15% of tf500
    traffic) clamp to near-zero deterministic greedy instead of being forced to `1.0`, while
    keeping `top_p=1.0`, `top_k=-1`, `min_p=0.0` so `--vocabulary-parallel-sampling` stays valid.
  - `served_model_name="DeepSeek-V4.1-Flash-1017"` for drop-in client compatibility.
"""

from __future__ import annotations

from dataclasses import replace

# Exported specification constants (importable even without ignition/torch installed).
RECIPE_NAME = "deepseek41_86kd"
CHECKPOINT_ALIAS = "deepseek-v4.1-flash-86kd"
SERVED_MODEL_NAME = "DeepSeek-V4.1-Flash-1017"
UPSTREAM_REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
UPSTREAM_REVISION = "1bae0e1088993b9b82de08f59de5be5a34e42170"

# Strictly positive lower bound required by `ignition.declaration.SamplingDefaults`
# (`>= 0x1p-126`). Client `temperature=0` clamps to `1e-6` (deterministic greedy).
TEMPERATURE_MIN = 1e-6
TEMPERATURE_MAX = 1.5
REPETITION_PENALTY_MIN = 1.0
REPETITION_PENALTY_MAX = 1.1

DEFAULT_EXPORT_SPEC = {
    "alias": CHECKPOINT_ALIAS,
    "served_model_name": SERVED_MODEL_NAME,
    "max_concurrency": 16,
    "max_concurrency_limit": 32,
    "image_concurrency": 4,
    "prefill_chunk_size": 4096,
    "mtp_draft_tokens": 7,
    "speculative_token_capacity": 128,
    "speculative_graph_budget": 64,
    "expert_scale_compression": "csf",
    "mla_compute_mode": "bf16",
    "draft_head_quantization": "nvfp4",
    "markov_head_quantization": "fp8",
    "vocabulary_parallel_sampling": True,
    "row_shard_prefill": True,
    "row_shard_attention": False,
    "packed_prefill": True,
    "vision": True,
    "temperature_range": (TEMPERATURE_MIN, TEMPERATURE_MAX),
    "repetition_penalty_range": (REPETITION_PENALTY_MIN, REPETITION_PENALTY_MAX),
}


def build_recipe():
    """Construct the live `ignition.declaration.Recipe` wrapping upstream deepseek41."""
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
    ckpt_86kd = replace(
        base_ckpt,
        alias=CHECKPOINT_ALIAS,
        served_model_name=SERVED_MODEL_NAME,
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

    params = DeepSeek41Parameters(
        max_concurrency=DEFAULT_EXPORT_SPEC["max_concurrency"],
        max_concurrency_limit=DEFAULT_EXPORT_SPEC["max_concurrency_limit"],
        prefill_chunk=DEFAULT_EXPORT_SPEC["prefill_chunk_size"],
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
        row_shard_attention=False,
        packed_prefill=True,
        speculation=SpeculationParameters(
            draft_tokens=DEFAULT_EXPORT_SPEC["mtp_draft_tokens"],
            max_draft_tokens=DEFAULT_EXPORT_SPEC["mtp_draft_tokens"],
            token_capacity=DEFAULT_EXPORT_SPEC["speculative_token_capacity"],
            packed_verification=True,
            draft_prefix_selection="gpu",
            graph_budget=DEFAULT_EXPORT_SPEC["speculative_graph_budget"],
        ),
        vision=VisionParameters(),
        prompt_logprobs=UPSTREAM_RECIPE.parameters.prompt_logprobs,
    )

    return replace(
        UPSTREAM_RECIPE,
        name=RECIPE_NAME,
        served_model_name=SERVED_MODEL_NAME,
        sampling_defaults=sampling,
        checkpoints=(ckpt_86kd,),
        parameters=params,
    )


def recipes():
    return (build_recipe(),)
